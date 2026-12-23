"""Run exact, serialized Q1/Q2 CPU gates against a revision-pinned llama.cpp build."""
import argparse
from collections import Counter
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

from q1_compare import SOURCE, SHARDS, TOKENS, digest, read_rows, verify

REVISION = "7b923e60af99239b876f33c192b736623ab573cf"
FIXTURES = {
    "short": (TOKENS, 2),
    "chat-boundary": ([248044, 248045, 872, 198, 9707, 248046, 198, 248045], 6),
    "repeat16": ([248045] + [9707]*15 + [248044, 198], 16),
    "eos-qsa": ([248045, 872, 198, 9707, 872, 198, 248044, 9707, 198, 872, 9707, 198, 9707], 10),
}
THRESHOLD = {"max_abs": 0, "top1_agreement": 1, "same_f32_bytes": True}
OVERHEAD_TARGET = 0.03


def compare_rows(reference, candidate):
    if not reference or len(reference) != len(candidate):
        raise ValueError("output count mismatch")
    if any(not a or len(a) != len(b) for a, b in zip(reference, candidate)):
        raise ValueError("vocabulary shape mismatch")
    if any(not math.isfinite(value) for rows in (reference, candidate) for row in rows for value in row):
        raise ValueError("non-finite logits")
    # Float comparisons alone do not detect a change in the sign of zero.
    exact = [a.tobytes() == b.tobytes() for a, b in zip(reference, candidate)]
    if all(exact):
        cosine = [1.0 if any(row) else None for row in reference]
        return dict(max_abs=0.0, mean_abs=0.0, max_relative=0.0,
                    cosine_min=min((value for value in cosine if value is not None), default=None),
                    kl_reference_to_candidate_max=0.0, top1_agreement=1.0, top5_overlap=1.0,
                    same_f32_bytes=True, first_different_output=None)

    worst, total, relative, items, top1, top5 = 0.0, 0.0, 0.0, 0, 0, 0.0
    cosine, kl = [], []
    for a, b in zip(reference, candidate):
        row_size = len(a)
        for x, y in zip(a, b):
            error = abs(x - y)
            worst = max(worst, error)
            relative = max(relative, error / max(abs(x), 1e-6))
            total += error
        items += row_size
        k = min(5, row_size)
        left = heapq.nsmallest(k, range(row_size), key=lambda i: (-a[i], i))
        right = heapq.nsmallest(k, range(row_size), key=lambda i: (-b[i], i))
        top1 += left[0] == right[0]
        top5 += len(set(left) & set(right)) / k
        norm = math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
        if norm:
            cosine.append(max(-1.0, min(1.0, sum(x*y for x, y in zip(a, b)) / norm)))
        a_max, b_max = max(a), max(b)
        a_sum = sum(math.exp(x - a_max) for x in a)
        b_sum = sum(math.exp(y - b_max) for y in b)
        kl.append(max(0.0, sum(math.exp(x - a_max) * ((x-a_max) - (y-b_max))
                               for x, y in zip(a, b)) / a_sum + math.log(b_sum / a_sum)))
    return dict(max_abs=worst, mean_abs=total/items, max_relative=relative,
                cosine_min=min(cosine, default=None), kl_reference_to_candidate_max=max(kl),
                top1_agreement=top1/len(reference), top5_overlap=top5/len(reference),
                same_f32_bytes=False, first_different_output=exact.index(False))


def check_trace(layers, tokens, prefill, traced_runs, expected_layers=40, expected_experts=256, expected_topk=8):
    # The last FFN is cropped to one output per llama_process call.
    outputs = tokens - prefill + 1
    if set(layers) != set(map(str, range(expected_layers))):
        return False
    for key, layer in layers.items():
        rows = (outputs if int(key) == expected_layers - 1 else tokens) * traced_runs
        if (layer["tokens"] != rows or layer["ids_tokens"] != rows
                or layer["experts"] != expected_experts or layer["topk"] != expected_topk
                or layer["selections"] != layer["topk"] * rows
                or any(layer[field] != outputs * traced_runs
                       for field in ("spans", "router_spans", "shared_spans"))
                or sum(layer["expert_counts"].values()) != layer["selections"]
                or any(not 0 <= int(index) < layer["experts"] or not 0 < count <= rows
                       for index, count in layer["expert_counts"].items())
                or not 0 <= layer["mean_router_entropy_bits"] <= math.log2(layer["experts"]) + 1e-5):
            return False
    return True


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty timing sample")
    return {"n": len(values), "median": statistics.median(ordered),
            "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
            "mad": statistics.median(abs(x - statistics.median(ordered)) for x in ordered)}


def summarize_pairs(runs):
    if not runs or len(runs) % 2:
        raise ValueError("incomplete OFF/ON pairs")
    if any(not r["step_s"] or any(not math.isfinite(t) or t <= 0 for t in r["step_s"]) for r in runs):
        raise ValueError("invalid timing")
    values = {"prefill_s": [], "decode_s": [], "minor_faults": [], "major_faults": []}
    ratios = []
    for first, second in zip(runs[::2], runs[1::2]):
        if first["hook"] == second["hook"]:
            raise ValueError("missing OFF/ON pair")
        off, on = (second, first) if first["hook"] else (first, second)
        ratios.append(sum(on["step_s"]) / sum(off["step_s"]) - 1)
        for name, getter in (
            ("prefill_s", lambda r: r["step_s"][0]),
            ("decode_s", lambda r: sum(r["step_s"][1:])),
            ("minor_faults", lambda r: r.get("minor_faults", 0)),
            ("major_faults", lambda r: r.get("major_faults", 0)),
        ):
            values[name].append((getter(off), getter(on)))
    return {"paired_overhead_fraction": distribution(ratios),
            **{name: {"off": distribution([a for a, _ in samples]),
                      "on": distribution([b for _, b in samples])}
               for name, samples in values.items()}}


def first_activation_difference(reference, candidate):
    def keyed(observations):
        repetitions = Counter()
        for item in observations:
            identity = item["position"], item["name"]
            repetitions[identity] += 1
            yield (*identity, repetitions[identity]), item

    other = dict(keyed(candidate))
    for key, old in keyed(reference):
        new = other.pop(key, None)
        if new != old:
            return {"position": key[0], "tensor": key[1], "occurrence": key[2],
                    "reference": old, "candidate": new}
    if other:
        key, new = next(iter(other.items()))
        return {"position": key[0], "tensor": key[1], "occurrence": key[2],
                "reference": None, "candidate": new}
    return None


def cmd_output(*command):
    return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()


def swap_snapshot():
    if platform.system() == "Darwin":
        return cmd_output("sysctl", "-n", "vm.swapusage")
    swap = Path("/proc/swaps")
    if swap.is_file():
        return {"used_kib": sum(int(line.split()[3]) for line in swap.read_text().splitlines()[1:])}
    return None


def library_path(directory, stem):
    suffix = "dylib" if platform.system() == "Darwin" else "so"
    path = directory / f"lib{stem}.{suffix}"
    if not path.is_file():
        raise ValueError(f"missing library: {path.name}")
    return path


def provenance(source, libs, build_cache):
    if cmd_output("git", "-C", source, "rev-parse", "HEAD") != REVISION:
        raise ValueError("source checkout is not pinned to 7b923e60")
    source_diff = subprocess.check_output(["git", "-C", source, "diff", "--binary", "HEAD",
                                          "--", "src", "ggml", "include"])
    if source_diff:
        raise ValueError("native source has tracked changes relative to pinned upstream")
    names = {path.resolve() for path in libs.glob("lib*") if path.is_file()
             and (path.name.startswith("libllama") or path.name.startswith("libggml"))}
    result = {"declared_source_revision": REVISION,
              "source_tree": cmd_output("git", "-C", source, "rev-parse", "HEAD^{tree}"),
              "tracked_native_source_diff_sha256": hashlib.sha256(source_diff).hexdigest(),
              "libraries_sha256": {path.name: digest(path) for path in sorted(names)},
              "compiler": cmd_output("c++", "--version").splitlines()[:2],
              "system": {"os": platform.system(), "release": platform.release(), "isa": platform.machine()},
              "runtime_flags": {"gpu_layers": 0, "threads": 4, "ctx": 2048, "batch": 16,
                                "ubatch": 16, "kv": "f16", "mmap": True, "lazy": True,
                                "repack": False, "sampling": False, "template": False},
              "sources_sha256": {path.name: digest(path) for path in
                                 (SOURCE, SOURCE.with_name("q2_trace.h"), SOURCE.with_name("q1_activation_trace.h"), SOURCE.with_name("q1_compare.py"),
                                  SOURCE.with_name("q1_build_pair.sh"), Path(__file__))}}
    if build_cache:
        result["cmake_cache_sha256"] = digest(build_cache)
        result["cmake_options"] = {key: value for line in build_cache.read_text().splitlines()
                                   if "=" in line and (key := line.split("=", 1)[0]).startswith(("GGML_", "LLAMA_"))
                                   and key.endswith(":BOOL") and (value := line.split("=", 1)[1]) in ("ON", "OFF")}
        commands = build_cache.parent / "compile_commands.json"
        if commands.exists():
            files = [commands, *sorted(build_cache.parent.rglob("link.txt"))]
            result["build_commands"] = {str(f.relative_to(build_cache.parent)):
                hashlib.sha256(f.read_text().replace(str(source), "$SRC").encode()).hexdigest() for f in files}
            result["cpu_flags"] = sorted({arg for cmd in json.loads(commands.read_text())
                                          for arg in cmd["command"].split()
                                          if arg.startswith(("-march=", "-mcpu=", "-O", "-ffast-math", "-ffp-contract="))})
    return result


def compile_probe(source, libs, exe):
    for stem in ("llama", "ggml-base", "ggml-cpu"):
        library_path(libs, stem)
    flags = ["-DCOZY_TRACE", "-std=c++17", "-O2", "-I", source / "include", "-I", source / "ggml/include",
             "-L", libs, f"-Wl,-rpath,{libs}", SOURCE, "-lllama", "-lggml-base", "-o", exe]
    subprocess.run(["c++", *flags], check=True)
    return {"probe_binary_sha256": digest(exe), "probe_compile_options": ["-DCOZY_TRACE", "-std=c++17", "-O2"]}


def execute(exe, libs, model, temp, logs, fixture, label, order, activations=False, ggml=None):
    tokens, prefill = FIXTURES[fixture]
    output = temp / f"{label}.f32"
    env = {k: value for k, value in os.environ.items() if not k.startswith(("COZY_Q1_", "COZY_Q2_", "COZY_TRACE_",
                                                                          "LLAMA_", "GGML_", "DYLD_", "LD_"))}
    lib_key = "DYLD_LIBRARY_PATH" if platform.system() == "Darwin" else "LD_LIBRARY_PATH"
    env.update({lib_key: os.pathsep.join(map(str, [libs, ggml] if ggml else [libs])), "COZY_Q1_PREFILL": str(prefill), "COZY_Q2_ORDER": order})
    env["DYLD_PRINT_LIBRARIES" if platform.system() == "Darwin" else "LD_DEBUG"] = (
        "1" if platform.system() == "Darwin" else "libs")
    if activations:
        env["COZY_Q1_ACTIVATIONS"] = "1"
    logfile = logs / f"{label}.log"
    print(f"{label}: {order}", flush=True)
    with logfile.open("w") as err:
        run = subprocess.run([exe, model, output, str(len(order)), *map(str, tokens)],
                             env=env, stderr=err, stdout=subprocess.PIPE, timeout=1800, check=True)
    output_json = json.loads(run.stdout)
    if [r["hook"] for r in output_json["runs"]] != [mode == "1" for mode in order]:
        raise ValueError("probe state sequence mismatch")
    loaded = set()
    with logfile.open() as log:
        for line in log:
            if line.startswith("COZY_CPU_INFO "):
                output_json["cpu_system_info"] = line.partition(" ")[2].strip()
            if "/libllama." in line or "/libggml" in line:
                path = Path(line.strip().rsplit(" ", 1)[-1])
                if path.is_file() and path.name.startswith(("libllama", "libggml")):
                    loaded.add(path.resolve())
    for stem in ("llama", "ggml-base", "ggml"):
        directory = libs if stem == "llama" or not ggml else ggml
        if library_path(directory, stem).resolve() not in loaded:
            raise ValueError(f"dynamic loader did not confirm selected {stem} library")
    if ggml:
        cpu_dir = (ggml.parent / "libexec").resolve()
        if not any(p.parent == cpu_dir and p.name.startswith("libggml-cpu-") for p in loaded):
            raise ValueError("CPU plugin not observed")
    elif library_path(libs, "ggml-cpu").resolve() not in loaded:
        raise ValueError("CPU library not observed")
    if output_json["vocab"] != 248320:
        raise ValueError("unexpected vocabulary")
    output_json["loaded_libraries_sha256"] = {path.name: digest(path) for path in sorted(loaded)}
    rows = read_rows(output, output_json["vocab"], len(order), steps=len(tokens)-prefill+1)
    for measured, logits in zip(output_json["runs"], rows):
        measured["row_sha256"] = [hashlib.sha256(row).hexdigest() for row in logits]
        measured["logits_sha256"] = hashlib.sha256(b"".join(row.tobytes() for row in logits)).hexdigest()
    output.unlink()
    if activations:
        trace = json.loads(output.with_suffix(".f32.activations.json").read_text())
    elif "1" in order:
        trace = json.loads(output.with_suffix(".f32.json").read_text())
    else:
        trace = None
    return output_json, rows, trace


def main(args):
    source, libs, models = (path.resolve() for path in (args.source, args.libs, args.models))
    args.output.mkdir(parents=True)
    report = {"exact_gate": THRESHOLD, "target_overhead_fraction": OVERHEAD_TARGET,
              "provenance": provenance(source, libs, args.build_cache), "fixtures": {}}
    if args.require_matched_builds:
        other = args.other_lib.resolve()
        if other.samefile(libs) or not libs.samefile(source / "build/bin"):
            raise ValueError("expected independent build directories")
        second = provenance(other.parent.parent, other, other.parent / "CMakeCache.txt")
        if not second.get("build_commands") or second["build_commands"] != report["provenance"].get("build_commands"):
            raise ValueError("compile/link commands differ")
        report["other_provenance"] = second
    start = time.monotonic()
    verify(models)
    report.update(shards_before_sha256=SHARDS, verify_before_s=time.monotonic()-start, swap_before=swap_snapshot())
    passed = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            executable = temp / "probe"
            report["provenance"].update(compile_probe(source, libs, executable))
            model = models / next(iter(SHARDS))
            for fixture in args.fixture:
                tokens, prefill = FIXTURES[fixture]
                result = report["fixtures"][fixture] = {"tokens": tokens, "prefill": prefill}
                reference, rows, _ = execute(executable, libs, model, temp, args.output,
                                             fixture, f"{fixture}-reference", "000")
                result["reference"] = reference
                result["aa"] = [compare_rows(rows[0], other) for other in rows[1:]]
                if not all(check["same_f32_bytes"] for check in result["aa"]):
                    raise ValueError("Q1 A/A exact gate failed")
                if args.other_lib:
                    other, other_rows, _ = execute(executable, args.other_lib.resolve(), model, temp,
                                                    args.output, fixture, f"{fixture}-other", "000", ggml=args.other_ggml)
                    result["other"] = other
                    result["aa_other"] = [compare_rows(other_rows[0], other_row) for other_row in other_rows[1:]]
                    result["cross_build"] = compare_rows(rows[0], other_rows[0])
                    if not all(check["same_f32_bytes"] for check in result["aa_other"]):
                        raise ValueError("second build A/A failed")
                    if args.require_matched_builds and not result["cross_build"]["same_f32_bytes"]:
                        raise ValueError("separate build exact gate failed")
                    if args.diagnose and not result["cross_build"]["same_f32_bytes"]:
                        _, traced_a, trace_a = execute(executable, libs, model, temp, args.output, fixture,
                                                       f"{fixture}-diagnose-a", "0", activations=True)
                        _, traced_b, trace_b = execute(executable, args.other_lib.resolve(), model, temp,
                                                       args.output, fixture, f"{fixture}-diagnose-b", "0",
                                                       activations=True, ggml=args.other_ggml)
                        if not (compare_rows(rows[0], traced_a[0])["same_f32_bytes"] and
                                compare_rows(other_rows[0], traced_b[0])["same_f32_bytes"]):
                            raise ValueError("diagnostic observer changed logits")
                        result["first_observed_activation_difference"] = first_activation_difference(
                            trace_a, trace_b)
                        result["diagnostic_observations"] = [len(trace_a), len(trace_b)]
                if not args.pairs:
                    continue
                pairs = args.pairs if fixture == "short" else min(args.pairs, args.long_pairs)
                # The first pair is separately reported. System caches are not flushed.
                order = "01" + "".join("10" if i % 2 == 0 else "01" for i in range(pairs))
                timing, traced_rows, layers = execute(executable, libs, model, temp, args.output,
                                                      fixture, f"{fixture}-paired", order)
                result["paired"] = timing
                # Exact comparisons are independent for every context, including warm-up.
                result["q2"] = [compare_rows(rows[0], row) for row in traced_rows]
                result["trace_coverage"] = check_trace(layers, len(tokens), prefill, pairs+1)
                result["first_pair"] = summarize_pairs(timing["runs"][:2])
                result["warm_pairs"] = summarize_pairs(timing["runs"][2:])
                result["warm_median_meets_target"] = (
                    result["warm_pairs"]["paired_overhead_fraction"]["median"] <= OVERHEAD_TARGET)
                result["process_peak_rss_bytes"] = max(r.get("process_peak_rss_bytes", 0) for r in timing["runs"])
                (args.output / f"{fixture}-layers.json").write_text(json.dumps(layers, indent=2) + "\n")
                if not result["trace_coverage"] or not all(check["same_f32_bytes"] for check in result["q2"]):
                    raise ValueError("Q2 coverage or exact gate failed")
            passed = all(item.get("cross_build", {"same_f32_bytes": True})["same_f32_bytes"]
                         for item in report["fixtures"].values())
    finally:
        start = time.monotonic()
        try:
            verify(models)
            report["shards_after_sha256"] = SHARDS
        finally:
            report.update(verify_after_s=time.monotonic()-start, swap_after=swap_snapshot(),
                          exact_and_coverage_passed=passed and "shards_after_sha256" in report,
                          q2_executed=any("paired" in f for f in report["fixtures"].values()))
            (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--libs", type=Path, required=True)
    parser.add_argument("--build-cache", type=Path)
    parser.add_argument("--other-lib", type=Path, help="Second upstream build for Q1, same probe and IDs")
    parser.add_argument("--other-ggml", type=Path, help="Homebrew ggml/lib for diagnostic comparison")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--require-matched-builds", action="store_true", help="Require exact independently built A/A")
    options.add_argument("--diagnose", action="store_true", help="Observe bounded CPU stages on a divergent A/B")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", action="append", choices=FIXTURES)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--long-pairs", type=int, default=1)
    args = parser.parse_args()
    args.fixture = args.fixture or list(FIXTURES)
    if not 0 <= args.pairs <= 31 or not 1 <= args.long_pairs <= 31:
        parser.error("pairs must be 0–31 and long-pairs 1–31")
    if (args.require_matched_builds or args.diagnose) and not args.other_lib:
        parser.error("--require-matched-builds and --diagnose require --other-lib")
    if args.other_ggml and not args.diagnose:
        parser.error("--other-ggml is for --diagnose only")
    main(args)
