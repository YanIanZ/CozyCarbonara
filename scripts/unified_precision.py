"""Q3 one-tensor-at-a-time BF16 storage sensitivity, validation split only."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from cozyqwen_unified import load_package
from goal_retention import dataset
from train_unified import batch


@torch.no_grad()
def scan(model, rows):
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("validation only")
    x, pos, y = batch(rows)
    routes = {}

    def observe(name, k):
        def record(_, args, output):
            routes[name] = output.softmax(-1).argsort(dim=-1, descending=True, stable=True)[:, :k]
        return record

    handles = [model.native.router.register_forward_hook(observe("native", 2)),
               model.cozymind.bank.router.register_forward_hook(observe("mind", 1))]
    try:
        def score(params):
            z = torch.func.functional_call(model, params, (x, pos), strict=True)[0][:, -1]
            if not torch.isfinite(z).all():
                raise ValueError("invalid logits")
            return z, cross_entropy(z, y).item(), dict(routes)
        params = dict(model.named_parameters())
        base, ce, ids = score(params)
        results = {}
        for name, value in params.items():
            candidate = value.bfloat16().float()
            z, loss, observed = score({**params, name: candidate})
            results[name] = dict(storage_saved_bytes=2*value.numel(), ce_delta=loss-ce,
                logit_max_abs=(base-z).abs().max().item(),
                changed_answers=int((base.argmax(-1) != z.argmax(-1)).sum()),
                changed_slots={k:int((r != ids[k]).sum()) for k,r in observed.items()})
        return dict(scope="toy BF16 rounding then F32 execution", baseline_ce=ce, examples=len(rows),
                    routing_slots={k:v.numel() for k,v in ids.items()}, tensors=results)
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    selected = [r for r in dataset()[0] if r["split"] == "validation"]
    seeds = json.loads((args.root/"summary.json").read_text())["seeds"]
    print(json.dumps({seed:scan(load_package(args.root/seed, receipt["manifest_sha256"]), selected)
                      for seed,receipt in seeds.items()}, indent=2, allow_nan=False))
