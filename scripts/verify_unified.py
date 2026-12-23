"""U-M4. Compare one isolated native model against the standalone Python decoder."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import torch

from cozyqwen_unified import load_package
from cozytrain import sha
from goal_retention import dataset


def launch(folder, fingerprint, requests):
    # Deny the host model stores, repository, user directories and networking.
    profile = f'''(version 1)
(allow default)
(deny file-write* process-fork)
(deny file-read* (subpath "/Volumes/Ext") (subpath "/Users") (subpath "/private/tmp")
    (subpath "/private/var/folders"))
(allow file-read* (subpath {json.dumps(str(folder))}))
(deny network*)'''
    return subprocess.run(["/usr/bin/sandbox-exec", "-p", profile, str(folder/"engine"), fingerprint],
                          env={"LC_ALL": "C"}, cwd=folder, timeout=30, capture_output=True, text=True,
                          input="".join(json.dumps(q)+"\n" for q in requests))


def prove(package, engine, fingerprint):
    torch.set_num_threads(1)
    model = load_package(package, fingerprint)
    rows = [r for r in dataset()[0] if r["split"] == "test"]
    requests = [dict(tokens=r["tokens"], position=r["goal_position"] if mode=="anchor" else -1,
                     bypass=mode=="bypass", cancel=False)
                for r in rows for mode in ("anchor","off","bypass")]
    requests += [dict(cancel=True), requests[0]]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        for name in ("model.safetensors","manifest.json","config.json","tokenizer.json"):
            shutil.copyfile(package/name, folder/name)
        shutil.copy2(engine, folder/"engine")
        start = time.perf_counter()
        result = launch(folder, fingerprint, requests)
        elapsed = time.perf_counter()-start
        if result.returncode:
            raise ValueError((result.returncode, result.stderr))
        responses = [json.loads(line) for line in result.stdout.splitlines()]
        if (len(responses) != len(requests) or responses[-2] != {"cancelled": True, "steps": 0}
                or responses[0] != responses[-1]):
            raise ValueError("unexpected response, cancellation or stale session")
        payload = folder/"model.safetensors"
        raw = payload.read_bytes()
        payload.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        if launch(folder, fingerprint, requests[:1]).returncode != 1:
            raise ValueError("corrupt weights accepted")
        # Supply a valid file through a symlink to the original package. The OS must deny it.
        payload.unlink()
        payload.symlink_to((package / "model.safetensors").resolve())
        if launch(folder, fingerprint, requests[:1]).returncode != 1:
            raise ValueError("external source accessible in sandbox")
        payload.unlink()
        if launch(folder, fingerprint, requests[:1]).returncode != 1:
            raise ValueError("missing weights accepted")
    maxima = {}
    selections = {"native": 0, "mind": 0}
    seen = {}
    def observe(key, k):
        def hook(_, args, output):
            seen[key] = output.softmax(-1).argsort(dim=-1, descending=True, stable=True)[:, :k].flatten().tolist()
        return hook
    model.native.router.register_forward_hook(observe("native", 2))
    model.cozymind.bank.router.register_forward_hook(observe("mind", 1))
    with torch.no_grad():
        for q, answer in zip(requests[:-2], responses[:-2]):
            seen.clear()
            pos = None if q["position"] < 0 else torch.tensor([q["position"]])
            logits = model(torch.tensor([q["tokens"]]), pos, bypass=q["bypass"])[0][0]
            got = torch.tensor(answer["logits"])
            torch.testing.assert_close(logits, got, atol=.0002, rtol=.00002)
            for bank in selections:
                if answer[bank] != seen.get(bank, []):
                    raise ValueError(f"{bank} route mismatch")
                selections[bank] += len(answer[bank])
            mode = "bypass" if q["bypass"] else "off" if pos is None else "anchor"
            maxima[mode] = max(maxima.get(mode, 0.), (got-logits).abs().max().item())
    return dict(max_abs=maxima, atol=.0002, rtol=.00002, exact_routes=selections,
                requests_checked=len(requests)-2, cancellation=True, reset_exact=True, corrupt_rejected=True,
                missing_rejected=True, external_read_rejected=True, sandbox="macOS source and model stores denied, no network", native_process_seconds=elapsed,
                engine_sha256=sha(engine.read_bytes()), manifest_sha256=fingerprint)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("engine", type=Path)
    args = p.parse_args()
    summary = json.loads((args.root/"summary.json").read_text())
    values = {seed: prove(args.root/seed, args.engine, run["manifest_sha256"])
              for seed, run in summary["seeds"].items()}
    print(json.dumps(values, indent=2))
