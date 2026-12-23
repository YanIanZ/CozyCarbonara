"""Compare a single CPU library substitution with the rejected historical build."""
import argparse
import json
from pathlib import Path
import tempfile

from q1_matched import (SHARDS, TOKENS, compare_rows, compile_probe, digest, execute,
                        provenance, verify, distribution)


def kernel_stats(lines):
    groups = {"two_rows": [], "one_row": []}
    for line in lines:
        if not line.startswith("COZY_MMID "):
            continue
        dispatch, kernel, rows, k = map(int, line.split()[1:])
        if min(dispatch, kernel) < 0 or rows not in (1, 2) or k != 8:
            raise ValueError("unexpected MMID event")
        groups["two_rows" if rows == 2 else "one_row"].append((dispatch, kernel))
    # The last layer in prefill is also one row. Group by shape, not wall-clock phase.
    return {name: {"group_rows_us": distribution([t[0] for t in values]),
                   "kernel_with_barrier_us": distribution([t[1] for t in values])}
            for name, values in groups.items()}


def run(args):
    src = args.source.resolve()
    libs = src / "build/bin"
    out = args.output
    out.mkdir(parents=True)
    historical = Path(__file__).resolve().parents[1] / "reports/qwen4/q1-native/metrics.json"
    old = json.loads(historical.read_text())
    if old["tokens"] != TOKENS or old["shards"] != SHARDS:
        raise ValueError("historical fixture mismatch")
    report = {"provenance": provenance(src, libs, src / "build/CMakeCache.txt"),
              "source_sha256": {p.name: digest(p) for p in (Path(__file__),
                   Path(__file__).with_name("q1_cpu_variant.sh"),
                   Path(__file__).resolve().parents[1] / "native/q2-cpu-mmid.patch")},
              "historical_report_sha256": digest(historical), "fixture": "short", "runs": {}}
    verify(args.models)
    report["before"] = SHARDS
    try:
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            exe = temp / "probe"
            report.update(compile_probe(src, libs, exe))
            for name, directory in [("control", libs), ("no-fp16", args.variants / "no-fp16/lib"),
                                    ("kernel", args.variants / "kernel/lib")]:
                meta, rows, _ = execute(exe, directory.resolve(), args.models / next(iter(SHARDS)),
                                        temp, out, "short", name, "000")
                report["runs"][name] = meta
                hashes = meta["runs"][0]["row_sha256"]
                meta["historical_exact"] = {key: hashes == old[key]["runs"][0]["sha256_f32"]
                                            for key in ("reference", "research")}
                if any(r["row_sha256"] != hashes for r in meta["runs"]):
                    raise ValueError("non-deterministic variant")
                if name == "control":
                    control = rows[0]
                    loaded = meta["loaded_libraries_sha256"]
                    continue
                other = meta["loaded_libraries_sha256"]
                changed = [k for k in loaded if other.get(k) != loaded[k]]
                if loaded.keys() != other.keys() or len(changed) != 1 or not changed[0].startswith("libggml-cpu."):
                    raise ValueError("expected only CPU library to change")
                meta["relative_to_control"] = compare_rows(control, rows[0])
                if name == "kernel":
                    meta["timings"] = kernel_stats((out / "kernel.log").read_text().splitlines())
                    if not meta["relative_to_control"]["same_f32_bytes"]:
                        raise ValueError("instrumentation changed logits")
    finally:
        try:
            verify(args.models)
            report["after"] = SHARDS
        finally:
            (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "variants", "models", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())
