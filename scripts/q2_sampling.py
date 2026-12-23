"""Measure request sampling separately from full Q2. CPU short fixture only."""
import argparse
import json
from pathlib import Path
import tempfile

from q1_matched import (SHARDS, THRESHOLD, OVERHEAD_TARGET, TOKENS, check_trace, compare_rows,
                        compile_probe, digest, distribution, execute, provenance, verify, swap_snapshot)

BLOCK = 6


def schedule(offset):
    # A new process gets one warm-up pair, then five alternating block pairs.
    flags = "01"
    for i in range(offset, offset + 5):
        off = "0" * BLOCK
        sampled = "0" * (i % BLOCK) + "1" + "0" * (BLOCK - 1 - i % BLOCK)
        flags += sampled + off if i % 2 else off + sampled
    return flags


def paired_cost(runs):
    if len(runs) != 10 * BLOCK:
        raise ValueError("incomplete measurement")
    pairs = []
    for i in range(0, len(runs), 2 * BLOCK):
        blocks = [runs[i:i + BLOCK], runs[i + BLOCK:i + 2 * BLOCK]]
        blocks.sort(key=lambda b: sum(r["hook"] for r in b))
        if [sum(r["hook"] for r in b) for b in blocks] != [0, 1]:
            raise ValueError("bad sampling rate")
        costs = [sum(sum(r["step_s"]) for r in b) for b in blocks]
        pairs.append(dict(off_s=costs[0], sampled_s=costs[1], overhead=costs[1]/costs[0]-1))
    return pairs


def run(args):
    src = args.source.resolve()
    libs = src / "build/bin"
    args.output.mkdir(parents=True)
    report = dict(sample_every=BLOCK, exact_gate=THRESHOLD, target=OVERHEAD_TARGET,
                  provenance=provenance(src, libs, src / "build/CMakeCache.txt"),
                  runner_sha256=digest(Path(__file__)), pairs=[], sessions=[], swap_before=swap_snapshot())
    verify(args.models)
    report["before"] = SHARDS
    try:
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            exe = temp / "probe"
            report.update(compile_probe(src, libs, exe))
            for offset in (0, 5):
                data, rows, layers = execute(exe, libs, args.models / next(iter(SHARDS)), temp,
                                             args.output, "short", f"sample-{offset}", schedule(offset))
                if offset == 0:
                    reference = rows[0]
                if not check_trace(layers, len(TOKENS), 2, 6):
                    raise ValueError("sampling missed events")
                if not all(compare_rows(reference, row)["same_f32_bytes"] for row in rows):
                    raise ValueError("sampling changed logits")
                runs = data.pop("runs")
                data.update(warmup=runs[:2], order=schedule(offset),
                            peak_rss_bytes=max(r["process_peak_rss_bytes"] for r in runs),
                            major_faults=sum(r["major_faults"] for r in runs[2:]),
                            minor_faults=sum(r["minor_faults"] for r in runs[2:]))
                report["sessions"].append(data)
                report["pairs"].extend(paired_cost(runs[2:]))
                del rows
        report["overhead_fraction"] = distribution([p["overhead"] for p in report["pairs"]])
        report["sampled_median_meets_target"] = report["overhead_fraction"]["median"] <= OVERHEAD_TARGET
        report["exact_runs"] = 124
    finally:
        try:
            verify(args.models)
            report["after"] = SHARDS
        finally:
            report["swap_after"] = swap_snapshot()
            (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "models", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
