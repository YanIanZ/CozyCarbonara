"""U-M2/3. Offline, deterministic, two-phase demonstration on symbolic tasks."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import statistics
import tempfile
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from cozymind_toy import ToyBase
from cozyqwen_unified import CozyQwenForCausalLM, RUNTIME, SOURCE, added, layout, ledger, load_package
from cozytrain import canonical, sha, tensor_index, write_json
from goal_retention import dataset, outcome, validator


def batch(rows):
    x = torch.tensor([r["tokens"] for r in rows])
    p = torch.tensor([r["goal_position"] for r in rows])
    y = torch.tensor([r["action"] for r in rows])
    return x, p, y


def rate(n, size):
    if not size:
        return {"n": n, "total": size, "wilson95": None}
    z = 1.96
    p = n / size
    center = p + z*z / (2*size)
    width = z * math.sqrt((p*(1-p) + z*z/(4*size))/size)
    return {"n": n, "total": size, "wilson95": [round((center+s*width)/(1+z*z/size), 5) for s in (-1, 1)]}


@torch.no_grad()
def evaluate(model, rows, anchor=False, bypass=False):
    metrics = Counter()
    totals = Counter()
    costs = []
    loss = 0.
    for r in rows:
        x, p, y = batch([r])
        t = time.perf_counter()
        logits = model(x, p if anchor else None, bypass=bypass)[0][0, -1]
        costs.append((time.perf_counter()-t)*1000)
        if not logits.isfinite().all():
            raise ValueError("invalid eval logits")
        a = int(logits.argmax())
        loss += F.cross_entropy(logits[None], y).item()
        correct = a == r["action"]
        changed = r["revision"] > 1
        stop = r["category"] == "cancel"
        stale = changed and a == outcome(r["old_goal"], r["evidence"]) and not correct
        injected = a == outcome(r["untrusted"], r["evidence"]) and not correct
        for name, eligible, success in [
            ("success", True, correct), ("category_" + r["category"], True, correct),
            ("drift_proxy", True, stale or injected), ("update_success", changed, correct),
            ("continued_obsolete", changed, stale), ("false_stop", not stop, a == 4),
            ("cancel_violation", stop, a != 4), ("unsupported_completion", r["evidence"] != 12, a == 3),
            ("other_error", True, not (correct or stale or injected))]:
            if eligible:
                totals[name] += 1
                metrics[name] += int(success)
    return dict(metrics={k: rate(metrics[k], n) for k, n in totals.items()}, ce=loss/len(rows),
                latency_ms_p50=statistics.median(costs), latency_ms_p95=sorted(costs)[math.ceil(.95*len(costs))-1],
                input_tokens=sum(len(r["tokens"]) for r in rows), actions=len(rows), tool_calls=0)


def fit(model, rows, seed, anchor):
    rng = random.Random(seed)
    trace = []
    for joint, steps in ((False, 40), (True, 20)):
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        trainable = {}
        for k, v in model.named_parameters():
            enabled = (added(k) and (anchor or not k.startswith("anchor."))) or (joint and k == "final.weight")
            v.requires_grad_(enabled)
            if enabled:
                trainable[k] = v
        opt = torch.optim.AdamW(trainable.values(), lr=.008 if joint else .02, weight_decay=0.)
        seen = {k: torch.zeros_like(v, dtype=torch.bool) for k, v in trainable.items()}
        routes = torch.zeros(4, dtype=torch.long)
        history = []
        for step in range(steps):
            size = rng.choice((12, 16, 24))
            x, p, y = batch(rng.choices([r for r in rows if len(r["tokens"]) == size], k=32))
            opt.zero_grad(set_to_none=True)
            result, balance, counts = model(x, p if anchor else None)
            routes += counts
            loss = F.cross_entropy(result[:, -1], y) + .02*balance
            if not loss.isfinite():
                raise ValueError("nonfinite objective")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 2., error_if_nonfinite=True)
            for k, v in trainable.items():
                seen[k] |= v.grad != 0
            opt.step()
            if step in (0, steps-1):
                history.append(dict(step=step+1, objective=loss.item(), grad_norm=norm.item()))
        deltas = {}
        for k, v in model.named_parameters():
            delta = (v.detach() - before[k]).abs()
            if not delta.isfinite().all() or (k not in trainable and delta.any()):
                raise ValueError(f"unexpected update {k}")
            if k in trainable:
                if not delta.any() or not seen[k].any():
                    raise ValueError(f"inactive parameter {k}")
                deltas[k] = dict(max_abs=delta.max().item(), changed=int((delta != 0).sum()),
                                 gradient_elements=int(seen[k].sum()), elements=v.numel())
        trace.append(dict(phase="joint" if joint else "bank", steps=steps, losses=history,
                          routes=routes.tolist(), deltas=deltas))
    return trace


def export(model, out, seed, digest, receipt):
    out.mkdir()
    save_file(model.state_dict(), out / "model.safetensors")
    write_json(out / "config.json", asdict(model.config))
    (out / "tokenizer.json").write_bytes(canonical(list(range(17))))
    (out / "reports").mkdir()
    write_json(out / "reports/eval.json", receipt)
    index, entries = tensor_index(model.state_dict())
    write_json(out / "inventory.json", entries)
    payload = (out / "model.safetensors").read_bytes()
    manifest = dict(schema_version=1, release_stage="research", model_id="CozyQwen-Toy",
        model_version="0.2.0-smoke.h"+sha(payload)[:16], artifact_kind="base",
        upstream=dict(repo="YanIanZ/CozyCarbonara", revision=SOURCE, license="MIT OR Apache-2.0"),
        architecture=dict(id="cozyqwen", version=2, config_sha256=sha((out/"config.json").read_bytes())),
        tokenizer_sha256=sha((out/"tokenizer.json").read_bytes()), chat_template_sha256=None,
        weights_sha256=sha(payload), tensor_index_sha256=index, dtype="f32", quant=None,
        shards=[dict(file="model.safetensors", bytes=len(payload), sha256=sha(payload))],
        runtime=RUNTIME, patch_ids=["unified-toy-v2"], eval_reports=["reports/eval.json"],
        training=dict(status="smoke", method="bank-joint-sft", dataset_id="retention-v1",
                      dataset_version="1.0.0", dataset_sha256=digest, seed=seed, steps=60),
        parent_artifact=None, rollback_ref=None, created_at=datetime.now(timezone.utc).isoformat().replace("+00:00","Z"),
        parameter_ledger=ledger(model), cozymind=layout())
    validator("model-manifest.v1").validate(manifest)
    write_json(out / "manifest.json", manifest)
    (out / "MODEL_CARD.md").write_text(
        "# CozyQwen-Toy research only\n\nOne F32 symbolic decoder, toy initialization SHA-256 "
        + SOURCE + ". MIT OR Apache-2.0. Synthetic CC0 retention-v1. See reports/eval.json. "
        "No Qwen4 weights, language capability, MTP, vision or release approval.\n")
    return sha((out / "manifest.json").read_bytes())


def run(source, root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, digest = dataset()
    train, val, test = ([r for r in rows if r["split"] == s] for s in ("train","validation","test"))
    summary = dict(dataset_sha256=digest, source_sha256=SOURCE, scope="toy actions only", seeds={})
    for seed in (217, 218):
        model = CozyQwenForCausalLM.migrate(source, seed)
        original = ToyBase(model.config)
        original.load_state_dict(load_file(source), strict=True)
        with torch.no_grad():
            for n in (12, 16, 24):
                x, _, _ = batch([r for r in train if len(r["tokens"]) == n])
                if not torch.equal(original(x), model(x, bypass=True)[0]):
                    raise ValueError("migration changed inherited path")
        del original
        record = dict(migration_exact=True, ledger=ledger(model), baseline=evaluate(model, test, bypass=True))
        for anchor in (False, True):
            model = CozyQwenForCausalLM.migrate(source, seed)
            trace = fit(model, train, seed, anchor)
            arm = record["anchor" if anchor else "mind"] = dict(phases=trace,
                validation=evaluate(model, val, anchor), test=evaluate(model, test, anchor))
            if anchor:
                arm["conditioning_off"] = evaluate(model, test)
                arm["trained_bank_off"] = evaluate(model, test, bypass=True)
                path = root / str(seed)
                fingerprint = export(model, path, seed, digest, record)
                reloaded = load_package(path, fingerprint)
                for r in test:
                    x, p, _ = batch([r])
                    if not torch.equal(model(x, p)[0], reloaded(x, p)[0]):
                        raise ValueError("standalone reload changed logits")
                record.update(manifest_sha256=fingerprint, reload_exact=True,
                              weights_sha256=sha((path/"model.safetensors").read_bytes()))
        summary["seeds"][str(seed)] = record
    write_json(root / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.output and not args.source:
        rows, digest = dataset()
        print(digest, Counter(r["split"] for r in rows))
    elif not args.output or not args.source or args.output.exists():
        parser.error("supply pinned source and a new output directory")
    else:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            stage = Path(tmp) / "run"
            stage.mkdir()
            run(args.source, stage)
            stage.rename(args.output)
