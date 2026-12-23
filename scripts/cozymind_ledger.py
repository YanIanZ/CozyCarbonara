"""Count pinned Qwen4 checkpoint parameters using safetensors headers only."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import mmap
from pathlib import Path
import re
import struct
import time
from urllib.request import Request, urlopen

BASE = "https://huggingface.co/Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
MAX_HEADER = 256 << 10
METADATA = {
    "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    "model.safetensors.index.json": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
}
TOKENIZER_ASSETS = {
    "tiktoken.model": ("0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315", 5 << 20),
    "tokenizer-compat/tokenizer.json": ("acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e", 14 << 20),
    "tokenizer-compat/chat_template.jinja": ("33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", 32 << 10),
    "tokenization_qwen4.py": ("ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18", 32 << 10),
    "encoding_qwen4.py": ("65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7", 64 << 10),
}
DTYPE_BYTES = {"BF16": 2, "F32": 4, "F16": 2, "I64": 8, "I32": 4, "U64": 8,
               "U32": 4, "I8": 1, "U8": 1, "BOOL": 1}
PACKED_TRUNK_EXPERT = re.compile(r"model\.language_model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)")
PLE_TABLE = re.compile(r"model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight")
PLE_BUFFERS = {"layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key {name!r}")
        result[name] = value
    return result


def decode(data):
    return json.loads(data, object_pairs_hook=parse_object)


def fetch(url, limit, byte_range=None):
    headers = {"Accept-Encoding": "identity", "User-Agent": "CozyQwen-C0-header-audit/1"}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}"
    last_error = None
    for retry in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=25) as reply:
                size = None
                if byte_range is not None:
                    # Refuse the body when the CDN ignores Range or changes the requested offset.
                    content_range = reply.headers.get("Content-Range", "")
                    match = re.fullmatch(rf"bytes {start}-{end}/(\d+)", content_range)
                    if reply.status != 206 or match is None or int(match[1]) <= end:
                        raise ValueError(f"invalid partial response for {url.rsplit('/', 1)[-1]}")
                    size = int(match[1])
                length = reply.headers.get("Content-Length")
                if byte_range is not None and (length is None or int(length) != limit):
                    raise ValueError("partial response does not declare the requested length")
                if length is not None and int(length) > limit:
                    raise ValueError(f"response exceeds {limit} bytes")
                data = reply.read(limit if byte_range is not None else limit + 1)
                if len(data) > limit or (byte_range is not None and len(data) != limit):
                    raise ValueError(f"unexpected response length {len(data)}")
                return data, size
        except OSError as error:
            last_error = error
            if retry < 2:
                time.sleep(0.5 * (retry + 1))
    raise last_error


def read_header(file, names):
    url = f"{BASE}/resolve/{REV}/{file}"
    prefix, total_size = fetch(url, 8, (0, 7))
    length, = struct.unpack("<Q", prefix)
    if not 0 < length <= MAX_HEADER:
        raise ValueError(f"invalid header size {length} in {file}")
    raw, confirmed_size = fetch(url, length, (8, 7 + length))
    if confirmed_size != total_size:
        raise ValueError(f"size changed across range responses for {file}")
    header = decode(raw)
    header.pop("__metadata__", None)
    if set(header) != names:
        raise ValueError(f"header/index name mismatch in {file}")
    cursor = 0
    for name, value in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"]):
        shape = value["shape"]
        dtype = value["dtype"]
        start, end = value["data_offsets"]
        if any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ValueError(f"invalid dimensions for {name}")
        if start != cursor or end - start != math.prod(shape) * DTYPE_BYTES[dtype]:
            raise ValueError(f"inconsistent tensor ranges for {name}")
        cursor = end
    if cursor + length + 8 != total_size:
        raise ValueError(f"header/file payload mismatch for {file}")
    return header, {"file": file, "header_sha256": sha(prefix + raw), "header_bytes": length + 8,
                    "payload_bytes": cursor, "file_bytes": total_size, "tensor_count": len(header)}


def category(name):
    if name.startswith("model.visual."):
        return "vision"
    if name.startswith("mtp."):
        return "mtp"
    if name.startswith("model.language_model.layers.1.ple."):
        if PLE_TABLE.fullmatch(name):
            return "ple_table"
        return "ple_buffers" if name.rsplit(".", 1)[-1] in PLE_BUFFERS else "ple_compute"
    if name == "lm_head.weight" or name.startswith("model.language_model."):
        return "primary"
    raise ValueError(f"unclassified checkpoint tensor: {name}")


def summarize(config, tensors):
    groups = {}
    by_dtype = Counter()
    expert_count = config["num_experts"]
    base_selected_experts = config["num_experts_per_tok"]
    expert_total = 0
    packed_experts = 0
    for name, value in tensors.items():
        kind = category(name)
        shape = value["shape"]
        dtype = value["dtype"]
        elements = math.prod(shape)
        group = groups.setdefault(kind, {"tensors": 0, "elements": 0, "payload_bytes": 0})
        group["tensors"] += 1
        group["elements"] += elements
        group["payload_bytes"] += elements * DTYPE_BYTES[dtype]
        by_dtype[dtype] += 1
        if PACKED_TRUNK_EXPERT.fullmatch(name):
            if shape[0] != expert_count:
                raise ValueError(f"unexpected packed expert tensor {name}")
            expert_total += elements
            packed_experts += 1
    if packed_experts != 2 * config["num_hidden_layers"]:
        raise ValueError("unexpected count of packed trunk experts")
    embedding = tensors["model.language_model.embed_tokens.weight"]
    lm_head = tensors["lm_head.weight"]
    if config["tie_word_embeddings"] or embedding["shape"] != lm_head["shape"]:
        raise ValueError("checkpoint does not match the untied input/output embedding assumption")

    primary = groups["primary"]["elements"] + groups["ple_compute"]["elements"]
    always = primary - expert_total - math.prod(embedding["shape"])
    base_active = always + embedding["shape"][-1] + expert_total // expert_count * base_selected_experts
    return groups, dict(sorted(by_dtype.items())), {
        "primary_including_ple_compute": primary,
        "text_including_mtp_and_ple": primary + groups["ple_table"]["elements"] + groups["mtp"]["elements"],
        "including_vision_excluding_buffers": sum(group["elements"] for name, group in groups.items()
                                                 if name != "ple_buffers"),
        "stored_tensor_elements_including_buffers": sum(group["elements"] for group in groups.values()),
        "packed_routed_expert_elements": expert_total,
        "base_active_primary_estimate_per_token": base_active,
    }


def plan(config, totals):
    width = config["hidden_size"]
    expert_width = config["moe_intermediate_size"]
    layers = config["num_hidden_layers"]
    experts_per_layer = 40
    elements_per_expert = 3 * width * expert_width
    routers = layers * width * experts_per_layer
    expert_elements = layers * experts_per_layer * elements_per_expert
    added = expert_elements + routers
    active = {f"top_{rank}": layers * rank * elements_per_expert + routers for rank in (1, 2)}
    return {
        "design": "one bias-free residual MoE bank per decoder layer; fixed residual scale",
        "hidden_width": width, "expert_width": expert_width, "layers": layers,
        "experts_per_layer": experts_per_layer, "experts_total": layers * experts_per_layer,
        "parameters_per_expert": elements_per_expert, "expert_parameters": expert_elements,
        "router_parameters": routers, "added_parameters": added,
        "target_deviation_percent": (added - 5_000_000_000) / 50_000_000,
        "primary_parameters": totals["primary_including_ple_compute"] + added,
        "language_parameters_including_ple_and_mtp": totals["text_including_mtp_and_ple"] + added,
        "selected_added_parameters_per_token": active,
        "selected_primary_estimate_per_token": {
            rank: totals["base_active_primary_estimate_per_token"] + count for rank, count in active.items()
        },
        "added_bf16_weights_bytes": added * 2,
        "adamw_example_bf16_weights_and_grad_fp32_master_and_moments_bytes": added * 16,
    }


def audit():
    metadata = {}
    for name, expected in METADATA.items():
        data, _ = fetch(f"{BASE}/raw/{REV}/{name}", 2 << 20)
        if sha(data) != expected:
            raise ValueError(f"unexpected hash for {name}")
        metadata[name] = decode(data)
    license_body, _ = fetch(f"{BASE}/raw/{REV}/LICENSE", 64 << 10)
    license_hash = sha(license_body)
    if license_hash != "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a":
        raise ValueError("unexpected license hash")
    index = metadata["model.safetensors.index.json"]
    weight_map = index["weight_map"]
    files = {}
    for name, filename in weight_map.items():
        if re.fullmatch(r"model-\d{5}-of-00033\.safetensors", filename) is None:
            raise ValueError(f"unexpected index filename {filename}")
        files.setdefault(filename, set()).add(name)
    tensors, shards = {}, []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for header, shard in pool.map(lambda name: read_header(name, files[name]), sorted(files)):
            tensors.update(header)
            shards.append(shard)
    indexed_bytes = sum(s["payload_bytes"] for s in shards)
    if set(tensors) != set(weight_map) or len(shards) != 33 or indexed_bytes != index["metadata"]["total_size"]:
        raise ValueError("published checkpoint index and combined shard headers disagree")

    config = metadata["config.json"]["text_config"]
    groups, by_dtype, totals = summarize(config, tensors)
    examples = [
        "model.language_model.embed_tokens.weight", "lm_head.weight",
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.3.mlp.shared_expert.gate_proj.weight",
        "mtp.fc_hidden.weight",
    ]
    return {
        "audit": "safetensors header ranges only; no tensor payload downloaded",
        "source": {"repo": "Qwen/Qwen4-35B-A3B", "revision": REV, "license": "Apache-2.0",
                   "license_sha256": license_hash, "metadata_sha256": METADATA},
        "safetensors": {
            "tensor_count": len(tensors), "payload_bytes": indexed_bytes,
            "file_bytes": sum(s["file_bytes"] for s in shards),
            "header_bytes_read": sum(s["header_bytes"] for s in shards),
            "tensor_counts_by_dtype": by_dtype, "categories": groups, "totals": totals, "shards": shards,
            "example_tensors": {name: {"shape": tensors[name]["shape"], "dtype": tensors[name]["dtype"]}
                                for name in examples},
        },
        "cozymind": plan(config, totals),
    }


def audit_gguf(directory):
    # Reuse the pinned Q1 shard names and the existing GGUF header reader.
    from cozyqwen_gguf import SHARDS, STRING, UINT32, inspect_shard, scalar

    ggml_types = {
        0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
        16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 20: "IQ4_NL", 22: "IQ2_S", 30: "BF16",
    }
    tensors_by_type = Counter()
    mtp_tensors = 0
    logical_elements = 0
    files = []
    train_context = None
    mtp_layers = None
    ng_table = None
    for name, expected in SHARDS.items():
        with (directory / name).open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
            metadata, tensors, _, _, _, _ = inspect_shard(data)
            architecture = scalar(data, metadata, "general.architecture", STRING)
            if architecture is not None:
                if architecture != "qwen4exp" or train_context is not None:
                    raise ValueError(f"unexpected architecture metadata on {name}")
                train_context = scalar(data, metadata, "qwen4exp.context_length", UINT32)
                mtp_layers = scalar(data, metadata, "qwen4exp.nextn_predict_layers", UINT32)
            files.append({"name": name, "bytes": len(data), "pinned_sha256": expected,
                          "tensor_count": len(tensors)})
            for tensor, shape, dtype, _ in tensors:
                logical_elements += math.prod(shape)
                tensors_by_type[ggml_types[dtype]] += 1
                mtp_tensors += tensor.startswith("blk.40.")
                if tensor == "per_layer_token_embd.weight":
                    if ng_table is not None:
                        raise ValueError("duplicate n-gram tensor across shards")
                    ng_table = {"shape_ggml": shape, "dtype": ggml_types[dtype], "shard": name}
    return {
        "source": {"repo": "unsloth/Qwen4-35B-A3B-GGUF",
                   "revision": "3260a77d6f04ad2a5b227b1915b6a1d148140fad"},
        "verification": "local header inspection; SHA-256 values are pinned reference digests",
        "files": files, "stored_file_bytes": sum(f["bytes"] for f in files),
        "tensor_counts_by_dtype": dict(tensors_by_type), "tensor_count": sum(tensors_by_type.values()),
        "logical_tensor_elements": logical_elements, "train_context": train_context,
        "mtp_layers": mtp_layers, "mtp_block_tensor_count": mtp_tensors, "ple_table": ng_table,
        "vision": "vision projector is a separate artifact; this audit reads the two text shards",
    }


def audit_tokenizer_assets():
    results = {}
    for name, (expected, max_bytes) in TOKENIZER_ASSETS.items():
        data, _ = fetch(f"{BASE}/resolve/{REV}/{name}", max_bytes)
        if sha(data) != expected:
            raise ValueError(f"unexpected tokenizer asset hash for {name}")
        results[name] = {"sha256": expected, "bytes": len(data)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-dir", type=Path, help="audit the existing two local GGUF text shards")
    parser.add_argument("--tokenizer-assets", action="store_true",
                        help="verify pinned tokenizer data, Jinja and source without executing them")
    args = parser.parse_args()
    report = audit()
    if args.tokenizer_assets:
        report["tokenizer_assets"] = audit_tokenizer_assets()
    if args.gguf_dir is not None:
        report["gguf"] = audit_gguf(args.gguf_dir)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
