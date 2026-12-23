"""Check native CPU CozyMind routing and logits against a trained toy artifact."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

from cozytrain import ROOT, FIXTURE, canonical, dataset, sha, tensor_index


def checked_state(path, expected, shard_sha):
    import torch
    from safetensors.torch import load_file

    if sha(path.read_bytes()) != shard_sha:
        raise ValueError("weight file checksum mismatch")
    state = load_file(path)
    if set(state) != set(expected):
        raise ValueError("unexpected or missing tensor")
    if any(v.shape != expected[k].shape or v.dtype != torch.float32 or not torch.isfinite(v).all()
           for k, v in state.items()):
        raise ValueError("invalid tensor shape, dtype or values")
    return state


def verify(artifact, dataset_path, ggml=None):
    import torch
    from cozymind_toy import Config, ToyBase, ToyCandidate

    torch.set_num_threads(1)
    rows, provenance = dataset(dataset_path)
    identity = json.loads((artifact / "config.json").read_text())
    manifest = json.loads((artifact / "manifest.json").read_text())
    base_manifest = (artifact / "base-manifest.json").read_bytes()
    parent = json.loads(base_manifest)
    from jsonschema import Draft202012Validator
    validator = Draft202012Validator(json.loads((ROOT / "schemas/model-manifest.v1.schema.json").read_text()),
                                     format_checker=Draft202012Validator.FORMAT_CHECKER)
    for item, kind, filename in ((parent, "base", "base.safetensors"), (manifest, "adapter", "adapter.safetensors")):
        validator.validate(item)
        if (item["artifact_kind"] != kind or item["dtype"] != "f32"
                or item["architecture"] != {"id": "cozymind-toy", "version": 1,
                                            "config_sha256": sha((artifact / "config.json").read_bytes())}
                or item["tokenizer_sha256"] != sha((artifact / "tokenizer.json").read_bytes())
                or item["shards"] != [{"file": filename, "bytes": (artifact / filename).stat().st_size,
                                       "sha256": item["weights_sha256"]}]):
            raise ValueError("manifest payload mismatch")
    if (identity["method"] != "cozymind" or identity["dataset"] != provenance
            or sha((artifact / "config.json").read_bytes()) != manifest["architecture"]["config_sha256"]
            or sha(base_manifest) != manifest["parent_artifact"]["manifest_sha256"]):
        raise ValueError("artifact is not a compatible CozyMind toy run")
    if identity["config"] != vars(Config(top_k=identity["config"]["top_k"],
                                        insertion=identity["config"]["insertion"])) or identity["config"]["top_k"] not in (1, 2):
        raise ValueError("unrecognized toy dimensions")
    config = Config(**identity["config"])
    if (artifact / "tokenizer.json").read_bytes() != canonical(list(range(config.vocab))):
        raise ValueError("tokenizer mismatch")
    candidate = ToyCandidate(ToyBase(config), config, "cozymind")
    for module, first, filename in [
        (candidate.base, parent, "base.safetensors"),
        (candidate.extension, manifest, "adapter.safetensors"),
    ]:
        state = checked_state(artifact / filename, module.state_dict(), first["weights_sha256"])
        if tensor_index(state)[0] != first["tensor_index_sha256"]:
            raise ValueError("tensor index checksum mismatch")
        module.load_state_dict(state, strict=True)
    bank = candidate.extension.bank
    layout = manifest["cozymind"]
    shapes = {k: list(v.shape) for k, v in bank.state_dict().items()}
    shapes["router"] = shapes.pop("router.weight")
    if (not layout or layout["layers"] != 1 or layout.get("bypass") != "skip-bank"
            or layout.get("activation_policy") != "topk-full-softmax" or layout.get("expert_shapes") != shapes or not layout["enabled"]
            or any(layout[k] != identity["config"][k] for k in
                   ("top_k", "expert_width", "expert_count", "insertion", "hidden_size"))
            or manifest["parameter_ledger"]["added_primary"] != sum(p.numel() for p in candidate.extension.parameters())):
        raise ValueError("manifest does not describe loaded bank")
    inputs = torch.tensor([x for x, _ in rows["test"]])
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        library = Path(tmp) / "cozymind-reference.so"
        flags = []
        source = ROOT / "native/cozymind_toy.cpp"
        if ggml:
            from q1_matched import REVISION, cmd_output
            ggml = ggml.resolve()
            if (cmd_output("git", "-C", ggml, "rev-parse", "HEAD") != REVISION or
                    cmd_output("git", "-C", ggml, "status", "--porcelain", "--", "ggml")):
                raise ValueError("expected clean pinned ggml")
            source = ROOT / "native/cozymind_ggml.cpp"
            libs = ggml / "build/bin"
            flags = ["-I", ggml / "ggml/include", "-L", libs, f"-Wl,-rpath,{libs}", "-lggml-cpu", "-lggml-base"]
        subprocess.run(["c++", "-std=c++17", "-O2", "-shared", "-fPIC",
                        source, *flags, "-o", library], check=True)
        native = ctypes.CDLL(str(library)).cozymind_forward
        native.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_float]
        native.restype = ctypes.c_int
        state, pre_ffn = candidate.base.trunk(inputs)
        anchor = pre_ffn if config.insertion == "parallel_ffn" else candidate.base.mix(state)
        bank = candidate.extension.bank
        flat = anchor.reshape(-1, config.hidden_size).contiguous()
        output = torch.empty_like(flat)
        ids = torch.empty((len(flat), config.top_k), dtype=torch.int32)
        pointers = [flat, bank.router.weight, bank.gate, bank.up, bank.down, output, ids]
        status = native(*(v.data_ptr() for v in pointers), len(flat), config.hidden_size,
                        config.expert_width, config.expert_count, config.top_k,
                        candidate.extension.residual_logit.item())
        if status:
            raise ValueError(f"native bank returned {status}")
        expected_ids = bank.router(flat).softmax(-1).argsort(descending=True, stable=True)[:, :config.top_k]
        if not torch.equal(ids, expected_ids):
            raise ValueError("selected expert IDs differ")
        residual = candidate.extension(anchor)[0].reshape_as(output)
        torch.testing.assert_close(output, residual, atol=2e-5, rtol=2e-5)
        reference = candidate(inputs)[0]
        actual = candidate.base.final(candidate.base.mix(candidate.base.inject(state, output.reshape_as(anchor))))
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
        return {"backend": source.name, "residual_max_abs": (output - residual).abs().max().item(),
                "examples": len(inputs), "token_rows": len(flat), "expert_ids_equal": True, "atol": 2e-5,
                "rtol": 2e-5, "logits_max_abs": (actual - reference).abs().max().item(),
                "top_k": config.top_k, "insertion": config.insertion}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--dataset", type=Path, default=FIXTURE)
    parser.add_argument("--ggml", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.artifact, args.dataset, args.ggml), indent=2))
