"""Offline toy SFT. Dry-run by default; --steps and --output explicitly write weights."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures/cozytrain/addition-v1.jsonl"
FIELDS = {"id", "dataset_id", "version", "task", "input", "output", "source", "license",
          "consent", "difficulty", "language", "validation", "split"}
SPLITS = ("train", "validation", "test")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dataset(path):
    with path.open('rb') as stream:
        raw = stream.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("toy dataset exceeds 2 MB limit")
    rows = {split: [] for split in SPLITS}
    ids, problems, provenance = set(), set(), set()
    for line in raw.splitlines():
        row = json.loads(line)
        if (not isinstance(row, dict) or set(row) != FIELDS or row.get("consent") is not True
                or row.get("task") != "modular_addition" or row.get("validation") != "mod17"
                or row.get("source") != "synthetic arithmetic fixture" or row.get("license") != "CC0-1.0"
                or row.get("difficulty") != "toy" or row.get("language") != "zxx" or row.get("split") not in SPLITS
                or not all(isinstance(row[k], str) and re.fullmatch(r"[a-zA-Z0-9._-]{1,80}", row[k])
                           for k in ("id", "dataset_id", "version"))
                or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", row["version"])):
            raise ValueError("invalid toy dataset record")
        pair = row["input"]
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(token) is not int or not 0 <= token < 17 for token in pair)
                or type(row["output"]) is not int or row["output"] != sum(pair) % 17):
            raise ValueError("invalid tokens or arithmetic label")
        problem = tuple(sorted(pair))
        if row["id"] in ids or problem in problems:
            raise ValueError("duplicate task id or commutative input pair")
        ids.add(row["id"])
        problems.add(problem)
        provenance.add((row["dataset_id"], row["version"]))
        rows[row["split"]].append((pair, row["output"]))
    if len(provenance) != 1 or not all(rows.values()):
        raise ValueError("expected one dataset revision with nonempty splits")
    dataset_id, version = provenance.pop()
    return rows, {"dataset_id": dataset_id, "dataset_version": version, "dataset_sha256": sha(raw)}


def tensor_index(state):
    inventory = [
        {"name": key, "dtype": str(tensor.dtype).removeprefix("torch."),
         "shape": list(tensor.shape),
         "sha256": sha(tensor.detach().cpu().contiguous().numpy().tobytes())}
        for key, tensor in sorted(state.items())
    ]
    return sha(canonical(inventory)), inventory


def train(args, rows, provenance):
    import torch
    from safetensors.torch import load_file, save_file
    from torch.nn import functional as F
    from cozymind_toy import Config, ToyBase, ToyCandidate

    begin = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    config = Config(top_k=args.top_k, insertion=args.insertion)
    data = {k: (torch.tensor([x for x, _ in v]), torch.tensor([y for _, y in v])) for k, v in rows.items()}
    base = ToyBase(config)
    # Calibrate the toy checkpoint on an identity continuation objective.
    # The arithmetic held-out split is never consulted by either optimizer.
    train_x, train_y = data["train"]
    base_optimizer = torch.optim.AdamW(base.parameters(), lr=0.02)
    for _ in range(32):
        base_optimizer.zero_grad()
        F.cross_entropy(base(train_x)[:, -1], train_x[:, -1]).backward()
        base_optimizer.step()
    base_optimizer.zero_grad(set_to_none=True)
    candidate = ToyCandidate(base, config, args.method)
    if args.init == "copy":
        candidate.initialize_from_native()
    optimizer = torch.optim.AdamW(candidate.extension.parameters(), lr=0.02)
    base_signature, _ = tensor_index(base.state_dict())
    initial = {k: v.detach().clone() for k, v in candidate.extension.state_dict().items()}
    seen = {k: torch.zeros_like(v, dtype=torch.bool) for k, v in candidate.extension.named_parameters()}
    counts = torch.zeros(config.expert_count, dtype=torch.int64) if args.method == "cozymind" else None
    signature = {"config": asdict(config), "method": args.method, "init": args.init, "seed": args.seed, "dataset": provenance}
    start_step = 0
    if args.resume:
        resume = torch.load(args.resume / "optimizer.pt", weights_only=True, map_location="cpu")
        if resume["config"] != signature or resume["base_signature"] != base_signature:
            raise ValueError("resume config, dataset or frozen base changed")
        restored = load_file(args.resume / "adapter.safetensors")
        if tensor_index(restored)[0] != resume["adapter_signature"]:
            raise ValueError("resume adapter and optimizer disagree")
        candidate.extension.load_state_dict(restored, strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        start_step = resume["steps"]
        initial, seen, counts = resume["initial"], resume["seen"], resume["counts"]
        for key, observed in seen.items():
            if observed.shape != candidate.extension.state_dict()[key].shape:
                raise ValueError("resume gradient shape mismatch")
    if start_step + args.steps > 400:
        raise ValueError("toy training is bounded to 400 cumulative steps")

    @torch.no_grad()
    def score(model, enabled):
        scores = {}
        for split, (inputs, outputs) in data.items():
            logits = model(inputs, enabled)[0][:, -1]
            scores[split] = {"loss": F.cross_entropy(logits, outputs).item(),
                             "accuracy": (logits.argmax(-1) == outputs).float().mean().item(),
                             "examples": len(outputs)}
        return scores

    baseline = score(candidate, False)
    starting = score(candidate, True)
    log = []
    for step in range(args.steps):
        optimizer.zero_grad()
        logits, balance, selected = candidate(train_x)
        loss = F.cross_entropy(logits[:, -1], train_y)
        objective = loss if balance is None else loss + 0.02 * balance
        if not torch.isfinite(objective):
            raise ValueError("nonfinite objective")
        objective.backward()
        if selected is not None:
            counts += selected
        for name, values in candidate.extension.named_parameters():
            if values.grad is None or not torch.isfinite(values.grad).all():
                raise ValueError(f"invalid gradient for {name}")
            seen[name] |= values.grad != 0
        grad_norm = torch.nn.utils.clip_grad_norm_(candidate.extension.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        if step in (0, args.steps - 1):
            log.append({"step": start_step + step + 1, "task_loss": loss.item(),
                        "grad_norm_before_clipping": grad_norm.item()})

    scores = score(candidate, True)
    merged = None
    merged_max_abs = None
    if args.method == "lora":
        merged = ToyBase(config).requires_grad_(False)
        merged.load_state_dict(base.state_dict(), strict=True)
        with torch.no_grad():
            merged.query.weight.add_(candidate.extension.b @ candidate.extension.a)
            merged_max_abs = 0.0
            for inputs, _ in data.values():
                expected, actual = candidate(inputs)[0], merged(inputs)
                torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)
                merged_max_abs = max(merged_max_abs, (actual - expected).abs().max().item())
    if any(not torch.isfinite(v).all() for v in candidate.extension.state_dict().values()):
        raise ValueError("nonfinite trained extension")
    if tensor_index(base.state_dict())[0] != base_signature or any(p.grad is not None for p in base.parameters()):
        raise ValueError("frozen base changed")
    delta = {k: (v.detach() - initial[k]).abs().max().item() for k, v in candidate.extension.state_dict().items()}
    if not any(d > 0 for d in delta.values()):
        raise ValueError("optimizer produced no change")
    if args.method == "cozymind" and (delta["bank.router.weight"] == 0 or not (counts > 0).all()):
        raise ValueError("router did not learn or left an unselected expert")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(prefix=".cozytrain-", dir=args.output.parent) as temp:
        stage = Path(temp) / "artifact"
        stage.mkdir()
        save_file(base.state_dict(), stage / "base.safetensors")
        save_file(candidate.extension.state_dict(), stage / "adapter.safetensors")
        optimizer_data = {"adapter_signature": tensor_index(candidate.extension.state_dict())[0],
                          "optimizer": optimizer.state_dict(), "steps": start_step + args.steps, "config": signature,
                          "base_signature": base_signature, "initial": initial, "seen": seen, "counts": counts}
        torch.save(optimizer_data, stage / "optimizer.pt")
        if merged is not None:
            save_file(merged.state_dict(), stage / "merged.safetensors")
            reopened = ToyBase(config).requires_grad_(False)
            reopened.load_state_dict(load_file(stage / "merged.safetensors"), strict=True)
            for inputs, _ in data.values():
                if not torch.equal(merged(inputs), reopened(inputs)):
                    raise ValueError("merged checkpoint reload changed logits")
        reloaded = ToyCandidate(ToyBase(config), config, args.method)
        reloaded.base.load_state_dict(load_file(stage / "base.safetensors"), strict=True)
        reloaded.extension.load_state_dict(load_file(stage / "adapter.safetensors"), strict=True)
        with torch.no_grad():
            held = data["test"][0]
            current = candidate(held)[0]
            if not torch.equal(current, reloaded(held)[0]):
                raise ValueError("reloaded logits changed")
            if not torch.equal(candidate(held, False)[0], base(held)):
                raise ValueError("disabled path changed")
        report = {
            **signature, "steps": start_step + args.steps, "torch_version": str(torch.__version__), "device": "cpu",
            "baseline": baseline, "starting_enabled": starting, "trained": scores, "training_log": log,
            "max_abs_weight_delta": delta,
            "trainable_tensors": {k: {"shape": list(v.shape), "nonzero_grad": int(seen[k].sum()),
                                      "changed": int((v.detach() != initial[k]).sum())}
                                  for k, v in candidate.extension.named_parameters()},
            "checkpoint_bytes": {p.name: p.stat().st_size for p in stage.iterdir()},
            "parameters": sum(v.numel() for v in candidate.extension.parameters()),
            "parameters_with_nonzero_gradient": sum(int(v.sum()) for v in seen.values()),
            "selected_expert_counts": None if counts is None else counts.tolist(),
            "disabled_bit_exact": True, "reload_bit_exact": True, "frozen_base_tensor_index_sha256": base_signature,
            "elapsed_seconds": time.perf_counter() - begin,
            "merged_logits_max_abs": merged_max_abs,
            "merged_reload_bit_exact": True if merged is not None else None,
            "merged": None if merged is None else score(lambda x, _: (merged(x), None, None), True),
        }
        (stage / "reports").mkdir()
        write_json(stage / "reports" / "evaluation.json", report)
        write_json(stage / "config.json", signature)
        write_manifest(stage, provenance, candidate, base_signature, report, merged)
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        stage.rename(args.output)
    return report


def write_manifest(output, provenance, candidate, base_signature, report, merged):
    # Payloads are hashed before publishing the manifest.
    from dataclasses import asdict
    created = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    config = asdict(candidate.config)
    config_hash = sha((output / "config.json").read_bytes())
    (output / "tokenizer.json").write_bytes(canonical(list(range(config["vocab"]))))
    tokenizer_hash = sha(canonical(list(range(config["vocab"]))))
    base, adapter = (output / name for name in ("base.safetensors", "adapter.safetensors"))

    def artifact(model_id, path, tensor_hash, kind):
        payload = path.read_bytes()
        payload_hash = sha(payload)
        return {"schema_version": 1, "model_id": model_id, "model_version": f"0.1.0-smoke.h{payload_hash[:16]}",
                "upstream": {"repo": "CozyCarbonara/cozymind-toy", "revision": base_signature,
                             "license": "MIT OR Apache-2.0"},
                "tokenizer_sha256": tokenizer_hash, "chat_template_sha256": None,
                "architecture": {"id": "cozymind-toy", "version": 1, "config_sha256": config_hash},
                "artifact_kind": kind, "weights_sha256": payload_hash, "tensor_index_sha256": tensor_hash,
                "dtype": "f32", "quant": None,
                "shards": [{"file": path.name, "bytes": len(payload), "sha256": payload_hash}],
                "runtime": {"backend": "torch", "abi": 1, "requires": ["toy-reference"]},
                "patch_ids": [], "eval_reports": ["reports/evaluation.json"] if kind == "adapter" else [],
                "training": None, "parent_artifact": None, "rollback_ref": None, "created_at": created,
                "parameter_ledger": {"base_primary": sum(v.numel() for v in candidate.base.parameters()),
                                     "base_auxiliary": 0, "added_primary": report["parameters"]
                                     if kind == "adapter" else 0, "vision": 0},
                "cozymind": None}

    parent = artifact("cozymind-toy-base", base, base_signature, "base")
    write_json(output / "base-manifest.json", parent)
    ref = {key: parent[key] for key in ("model_id", "model_version")}
    ref["manifest_sha256"] = sha((output / "base-manifest.json").read_bytes())
    tensor_hash, index = tensor_index(candidate.extension.state_dict())
    write_json(output / "tensor-index.json", index)
    model = artifact(f"cozymind-toy-{candidate.method}", adapter, tensor_hash, "adapter")
    model["parent_artifact"] = model["rollback_ref"] = ref
    model["training"] = {"status": "smoke", "method": candidate.method, **provenance,
                         "seed": report["seed"], "steps": report["steps"]}
    if candidate.method == "cozymind":
        bank = candidate.extension.bank
        model["cozymind"] = {"layers": 1, "expert_count": config["expert_count"], "hidden_size": config["hidden_size"],
                             "expert_width": config["expert_width"], "top_k": config["top_k"],
                             "insertion": config["insertion"], "enabled": True, "mtp_coverage": "not_applicable",
                             "vision_coverage": "not_applicable", "activation_policy": "topk-full-softmax",
                             "bypass": "skip-bank", "expert_shapes": {"gate": list(bank.gate.shape),
                             "up": list(bank.up.shape), "down": list(bank.down.shape),
                             "router": list(bank.router.weight.shape)}}
    from jsonschema import Draft202012Validator
    schema = json.loads((ROOT / "schemas/model-manifest.v1.schema.json").read_text())
    validator = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
    validator.validate(parent)
    validator.validate(model)
    write_json(output / "manifest.json", model)
    if merged is not None:
        merged_hash, merged_index = tensor_index(merged.state_dict())
        write_json(output / "merged-tensor-index.json", merged_index)
        merged_model = artifact("cozymind-toy-lora-merged", output / "merged.safetensors", merged_hash, "merged")
        merged_model["parent_artifact"] = {"model_id": model["model_id"], "model_version": model["model_version"],
                                           "manifest_sha256": sha((output / "manifest.json").read_bytes())}
        merged_model["rollback_ref"] = ref
        merged_model["training"] = model["training"]
        merged_model["eval_reports"] = model["eval_reports"]
        validator.validate(merged_model)
        write_json(output / "merged-manifest.json", merged_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=FIXTURE)
    parser.add_argument("--method", choices=["cozymind", "lora"], default="cozymind")
    parser.add_argument("--init", choices=["random", "copy"], default="random")
    parser.add_argument("--top-k", choices=[1, 2], type=int, default=1)
    parser.add_argument("--insertion", choices=["post_ffn", "parallel_ffn"], default="post_ffn")
    parser.add_argument("--seed", type=int, default=217)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    rows, provenance = dataset(args.dataset)
    if args.method == "lora" and (args.init != "random" or args.top_k != 1 or args.insertion != "post_ffn"):
        parser.error("CozyMind ablations do not apply to LoRA")
    if args.steps == 0 and args.output is None and args.resume is None:
        print(json.dumps({"mode": "dry-run", **provenance, "splits": {k: len(v) for k, v in rows.items()}}, indent=2))
        return
    if not (1 <= args.steps <= 400 and args.output and 0 <= args.seed < 2**32):
        parser.error("training requires --steps 1..400, --output and a uint32 seed")
    print(json.dumps(train(args, rows, provenance), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
