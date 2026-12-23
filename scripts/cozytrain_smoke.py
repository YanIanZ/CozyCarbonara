"""Offline, bounded training matrix. No network, model download or activation."""
import argparse
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

from cozytrain import FIXTURE, dataset, train, write_json
from cozymind_native_check import verify


def run(root, ggml=None):
    root.mkdir(parents=True)
    rows, provenance = dataset(FIXTURE)
    if provenance["dataset_sha256"] != "ec5ad2a23d9cb0a7613034ad29a7e2beec622fc65e6f33a9cb0b1a28958e013a":
        raise ValueError("frozen smoke split changed")
    summary = {"dataset": provenance, "seed": 217, "steps": 24,
               "scope": "synthetic mod17 CPU, research only", "runs": {}}

    def fit(name, method="cozymind", insertion="post_ffn", top_k=1, init="random", steps=24, resume=None):
        args = SimpleNamespace(output=root / name, method=method, insertion=insertion, top_k=top_k,
                               init=init, steps=steps, seed=217, resume=resume)
        report = train(args, rows, provenance)
        manifest = json.loads((args.output / "manifest.json").read_text())
        if "base" in summary and summary["base"] != report["frozen_base_tensor_index_sha256"]:
            raise ValueError("ablation used different backbone")
        summary["base"] = report["frozen_base_tensor_index_sha256"]
        result = {k: report[k] for k in ("parameters", "parameters_with_nonzero_gradient",
                  "training_log", "selected_expert_counts", "max_abs_weight_delta", "trainable_tensors",
                  "disabled_bit_exact", "reload_bit_exact", "checkpoint_bytes", "merged_logits_max_abs", "merged_reload_bit_exact")}
        for key in ("baseline", "starting_enabled", "trained", "merged"):
            if report[key]:
                result[key] = report[key]
        result.update(weights_sha256=manifest["weights_sha256"], tensor_index_sha256=manifest["tensor_index_sha256"])
        if method == "cozymind":
            result["native"] = verify(args.output, FIXTURE)
            if ggml:
                result["ggml"] = verify(args.output, FIXTURE, ggml)
        return result

    for insertion, k, init in product(("post_ffn", "parallel_ffn"), (1, 2), ("random", "copy")):
        key = f"{insertion}-{k}-{init}"
        summary["runs"][key] = fit(key, insertion=insertion, top_k=k, init=init)
    summary["runs"]["lora"] = fit("lora", method="lora")
    fit("half", steps=12)
    resumed = fit("resumed", steps=12, resume=root / "half")
    full = summary["runs"]["post_ffn-1-random"]
    for key in ("tensor_index_sha256", "trained", "selected_expert_counts", "trainable_tensors"):
        if resumed[key] != full[key]:
            raise ValueError(f"resume changed {key}")
    summary["resume_12_plus_12_exact"] = True
    write_json(root / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ggml", type=Path)
    args = parser.parse_args()
    run(args.output, args.ggml)
