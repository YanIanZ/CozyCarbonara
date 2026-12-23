"""Audit and package the pinned Qwen4 GGUF shards for CozyQwen's native loader."""
import argparse
from collections import Counter
import hashlib
import io
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import tempfile

from q1_compare import SHARDS

ARCH = "cozyqwen"
SOURCE_ARCH = "qwen4exp"
SCHEMA_VERSION = 1
HEADER = struct.Struct("<4sIQQ")
SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
UINT32, BOOL, STRING, ARRAY = 4, 7, 8, 9
BLOCK = 8 << 20


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


class Reader:
    def __init__(self, data, position=0):
        self.data = data
        self.position = position

    def take(self, size):
        start = self.position
        self.skip(size)
        return self.data[start:self.position]

    def skip(self, size):
        if size > len(self.data) - self.position:
            raise ValueError("incomplete GGUF header")
        self.position += size

    def unpack(self, fmt):
        layout = struct.Struct("<" + fmt)
        start = self.position
        self.skip(layout.size)
        return layout.unpack_from(self.data, start)

    def read_string(self):
        (size,) = self.unpack("Q")
        return self.take(size).decode("utf-8")

    def skip_value(self, kind):
        if kind == STRING:
            (size,) = self.unpack("Q")
            self.skip(size)
        elif kind == ARRAY:
            element, count = self.unpack("IQ")
            if element == STRING:
                if count > (len(self.data) - self.position) // 8:
                    raise ValueError("invalid GGUF string count")
                for _ in range(count):
                    self.skip_value(STRING)
            else:
                self.skip(SCALAR_BYTES[element] * count)
        else:
            self.skip(SCALAR_BYTES[kind])


def align(offset, alignment):
    return (offset + alignment - 1) // alignment * alignment


def inspect_shard(data):
    magic, version, n_tensors, n_kv = HEADER.unpack_from(data)
    if magic != b"GGUF" or version != 3 or not n_tensors or n_kv > len(data) // 12:
        raise ValueError("expected nonempty little-endian GGUF v3")
    rd = Reader(data, HEADER.size)
    metadata = {}
    for _ in range(n_kv):
        key = rd.read_string()
        (kind,) = rd.unpack("I")
        offset = rd.position
        rd.skip_value(kind)
        if key in metadata:
            raise ValueError(f"duplicate GGUF key {key}")
        metadata[key] = (kind, offset, rd.position)
    tensor_info = rd.position
    tensors = []
    for _ in range(n_tensors):
        name = rd.read_string()
        (rank,) = rd.unpack("I")
        if not 1 <= rank <= 4:
            raise ValueError(f"invalid rank for {name}")
        shape = rd.unpack("Q" * rank)
        dtype, offset = rd.unpack("IQ")
        tensors.append((name, shape, dtype, offset))

    alignment = scalar(data, metadata, "general.alignment", UINT32, 32)
    if alignment == 0 or alignment & (alignment - 1):
        raise ValueError("invalid GGUF alignment")
    tensor_end = rd.position
    payload = align(tensor_end, alignment)
    if any(offset % alignment or offset >= len(data) - payload for _, _, _, offset in tensors):
        raise ValueError("invalid GGUF tensor data offset")
    return metadata, tensors, tensor_info, tensor_end, payload, alignment


def scalar(data, metadata, key, kind, default=None):
    if key not in metadata:
        return default
    actual, start, end = metadata[key]
    if actual != kind:
        raise ValueError(f"unexpected GGUF type for {key}")
    if kind == STRING:
        return Reader(data, start).read_string()
    return int.from_bytes(data[start:end], "little")


def write_header(data, out, inventory, engram, attention, delta=False, moe=0, latent=0, residual=100):
    metadata, tensors, tensor_info, tensor_end, _, alignment = inventory
    architecture = scalar(data, metadata, "general.architecture", STRING)
    if architecture not in (None, SOURCE_ARCH) or any(key.startswith(f"{ARCH}.") for key in metadata):
        raise ValueError("expected an original Qwen4 shard")
    changes = {
        f"{ARCH}.schema_version": (UINT32, struct.pack("<I", SCHEMA_VERSION)),
        f"{ARCH}.base_architecture": (STRING, string(SOURCE_ARCH)),
        f"{ARCH}.engram_incremental": (BOOL, struct.pack("<?", engram)),
        f"{ARCH}.attention_budget": (UINT32, struct.pack("<I", attention)),
        f"{ARCH}.delta_joint_norm": (BOOL, struct.pack("<?", delta)),
        f"{ARCH}.moe_budget": (UINT32, struct.pack("<I", moe)),
        f"{ARCH}.latent_blend_percent": (UINT32, struct.pack("<I", latent)),
        f"{ARCH}.residual_ffn_percent": (UINT32, struct.pack("<I", residual)),
    }
    if architecture is None:
        changes["general.architecture"] = (STRING, string(ARCH))
    out.write(HEADER.pack(b"GGUF", 3, len(tensors), len(metadata) + len(changes)))
    for key, (kind, start, end) in metadata.items():
        if key.startswith(f"{SOURCE_ARCH}."):
            key = ARCH + key[len(SOURCE_ARCH):]
        out.write(string(key))
        out.write(struct.pack("<I", kind))
        out.write(string(ARCH) if key == "general.architecture" else data[start:end])
    for key, (kind, value) in changes.items():
        out.write(string(key))
        out.write(struct.pack("<I", kind))
        out.write(value)
    out.write(data[tensor_info:tensor_end])
    out.write(b"\0" * (align(out.tell(), alignment) - out.tell()))


def audit(models):
    shards = []
    for name in SHARDS:
        with (models / name).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            meta, tensors, _, _, payload, _ = inspect_shard(data)
            specs = {}
            for key in [
                "general.architecture", "general.file_type", "qwen4exp.context_length",
                "qwen4exp.block_count", "qwen4exp.expert_count", "qwen4exp.expert_used_count",
                "qwen4exp.attention.indexer.top_k", "qwen4exp.ple.ngram_size",
                "qwen4exp.nextn_predict_layers",
            ]:
                specs[key] = scalar(data, meta, key, STRING if key == "general.architecture" else UINT32)
            notable = {
                label: [
                    {"name": name, "ggml_shape": shape, "ggml_type": kind}
                    for name, shape, kind, _ in tensors
                    if needle in name
                ]
                for label, needle in {
                    "ple": "per_layer_token", "mtp": ".nextn.", "qsa": ".indexer.",
                    "delta": ".ssm_", "moe": "_exps.", "residual": ".hc_",
                }.items()
            }
            shards.append({
                "shard": name, "bytes": len(data), "tensor_data_offset": payload, "metadata": specs,
                "tensor_count": len(tensors), "ggml_type_counts": Counter(row[2] for row in tensors),
                "tensor_families": {
                    label: {"count": len(items), "examples": items[:3]} for label, items in notable.items()
                },
            })
    return shards


def copy_shard(source, expected, dest, engram, attention, **experiments):
    with source.open("rb") as original, mmap.mmap(original.fileno(), 0, access=mmap.ACCESS_READ) as data, dest.open("xb") as out:
        inventory = inspect_shard(data)
        _, _, _, _, payload, _ = inventory
        source_hash = hashlib.sha256(data[:payload])
        payload_hash = hashlib.sha256()
        header = io.BytesIO()
        write_header(data, header, inventory, engram, attention, **experiments)
        packed_header = header.getbuffer()
        output_hash = hashlib.sha256(packed_header)
        out.write(packed_header)
        for offset in range(payload, len(data), BLOCK):
            block = data[offset:offset + BLOCK]
            source_hash.update(block)
            payload_hash.update(block)
            output_hash.update(block)
            out.write(block)
        if source_hash.hexdigest() != expected:
            raise ValueError(f"source checksum mismatch for {source.name}")
        out.flush()
        os.fsync(out.fileno())
    return {"source": source.name, "source_sha256": expected, "file": dest.name,
            "payload_sha256": payload_hash.hexdigest(), "sha256": output_hash.hexdigest(),
            "bytes": dest.stat().st_size}


def package(models, output, engram=False, attention=0, delta=False, moe=0, latent=0, residual=100):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not (0 <= attention <= 2048 and attention % 4 == 0 and 0 <= moe <= 8
            and 0 <= latent <= 25 and 75 <= residual <= 125):
        raise ValueError("experiment outside the pinned Qwen4 v1 bounds")
    required = sum((models / shard).stat().st_size for shard in SHARDS) + BLOCK
    if shutil.disk_usage(output.parent).free < required:
        raise ValueError(f"need {required} free bytes on the output filesystem")
    with tempfile.TemporaryDirectory(prefix=".cozyqwen-", dir=output.parent) as temp:
        temp = Path(temp)
        complete = temp / "package"
        complete.mkdir()
        record = {
            "architecture": ARCH, "schema_version": SCHEMA_VERSION, "base_architecture": SOURCE_ARCH,
            "backend_base": "7b923e60af99239b876f33c192b736623ab573cf",
            "engram_incremental": engram, "attention_budget": attention,
            "delta_joint_norm": delta, "moe_budget": moe, "latent_blend_percent": latent,
            "residual_ffn_percent": residual, "shards": [],
        }
        prefix = f"CozyQwen-Arch{SCHEMA_VERSION}-UD-IQ2_XXS"
        for name, expected in SHARDS.items():
            split_suffix = name.rsplit("UD-IQ2_XXS", 1)[1]
            filename = prefix + split_suffix
            record["shards"].append(copy_shard(
                models / name, expected, complete / filename, engram, attention,
                delta=delta, moe=moe, latent=latent, residual=residual))
        (complete / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        complete.rename(output)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("audit")
    inspect.add_argument("models", type=Path)
    convert = commands.add_parser("package")
    convert.add_argument("models", type=Path)
    convert.add_argument("output", type=Path)
    convert.add_argument("--engram", action="store_true")
    convert.add_argument("--attention-budget", type=int, default=0)
    convert.add_argument("--delta", action="store_true")
    convert.add_argument("--moe-budget", type=int, default=0)
    convert.add_argument("--latent-blend", type=int, default=0)
    convert.add_argument("--residual-ffn-percent", type=int, default=100)
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit(args.models), indent=2))
    else:
        print(json.dumps(package(args.models, args.output, args.engram, args.attention_budget,
                                 args.delta, args.moe_budget, args.latent_blend,
                                 args.residual_ffn_percent), indent=2))


if __name__ == "__main__":
    main()
