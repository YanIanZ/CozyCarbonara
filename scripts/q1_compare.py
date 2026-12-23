"""Serial CPU control for CozyQwen. Uses local files only. Python >= 3.9."""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

SOURCE = Path(__file__).with_name("q1_logits.cpp")
TOKENS = [248045, 872, 198, 9707]
SHARDS = {
    "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf":
        "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b",
    "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf":
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def verify(models):
    for name, expected in SHARDS.items():
        if digest(models / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")


def read_rows(path, vocab, repeats, steps=None):
    values = array.array("f")
    values.frombytes(path.read_bytes())
    if steps is None:
        steps = len(TOKENS) - 1
    if vocab <= max(TOKENS) or len(values) != repeats * steps * vocab:
        raise ValueError("invalid logits shape")
    if not all(map(math.isfinite, values)):
        raise ValueError("non-finite logits")
    return [[values[j:j + vocab] for j in range(i, i + steps * vocab, vocab)]
            for i in range(0, len(values), steps * vocab)]


def top1(row):
    return row.index(max(row))


def compare(reference, candidate):
    if not reference or len(reference) != len(candidate):
        raise ValueError("step mismatch")
    worst = 0.0
    agreements = 0
    for a, b in zip(reference, candidate):
        if len(a) != len(b) or not a:
            raise ValueError("vocabulary mismatch")
        worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
        agreements += top1(a) == top1(b)
    return {"max_abs": worst, "top1_agreement": agreements / len(reference)}


def complete_trace(layers):
    # qwen4exp crops the last FFN to the requested output rows.
    if set(layers) != set(map(str, range(40))):
        return False
    for key, layer in layers.items():
        tokens = len(TOKENS) - int(key == "39")
        if (layer["tokens"] != tokens or layer["spans"] != len(TOKENS) - 1
                or sum(layer["expert_counts"].values()) != 8 * tokens
                or layer["selections"] != 8 * tokens
                or not 0 <= layer["mean_router_entropy_bits"] <= 8):
            return False
    return True


def probe(label, inc, ggml, lib, server, models, out, tmp, repeats):
    version = subprocess.check_output([server, "--version"], stderr=subprocess.STDOUT,
                                      text=True)
    if "commit 7b923e6" not in version:
        raise ValueError(f"unexpected backend version: {version}")
    exe = tmp / label
    raw = tmp / (label + ".f32")
    print(f"Building {label}", flush=True)
    trace_flags = ["-DCOZY_TRACE", "-lggml-base"] if label in ("trace", "disabled") else []
    subprocess.run(["c++", *trace_flags, "-std=c++17", "-O2", "-I", inc, "-I", ggml,
                    "-L", lib, f"-Wl,-rpath,{lib}", SOURCE, "-lllama",
                    "-o", exe], check=True)
    print(f"Evaluating {label} x{repeats}", flush=True)
    log = out / (label + ".log")
    env = {**os.environ, "COZY_TRACE_ON": str(int(label == "trace"))}
    for key in ("COZY_Q1_VARIANT", "COZY_Q1_METADATA_ONLY", "COZY_Q1_RESERVE_GRAPHS",
                "COZY_Q1_PREFILL", "COZY_Q1_ACTIVATIONS", "COZY_Q2_ORDER"):
        env.pop(key, None)
    with log.open("w") as err:
        data = json.loads(subprocess.check_output(
            [exe, models / next(iter(SHARDS)), raw, str(repeats), *map(str, TOKENS)],
            stderr=err, env=env))
    rows = read_rows(raw, data["vocab"], repeats)
    if len(data["runs"]) != repeats:
        raise ValueError("incomplete runs")
    for run, steps in zip(data["runs"], rows):
        run["sha256_f32"] = [hashlib.sha256(row).hexdigest() for row in steps]
        run["top1"] = list(map(top1, steps))
    data["libllama_sha256"] = digest(lib / "libllama.dylib")
    if (lib / "libggml-cpu.dylib").exists():
        data["cpu_sha256"] = digest(lib / "libggml-cpu.dylib")
    data["binary_sha256"] = digest(exe)
    data["version"] = next(line for line in version.splitlines() if "commit " in line)
    return data, rows


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    print("Checking both shards", flush=True)
    start = time.monotonic()
    verify(args.models)
    report = dict(model="CozyQwen", shards=SHARDS, tokens=TOKENS, ctx=2048,
                  batch=16, ubatch=16, threads=4, gpu_layers=0, mmap=True,
                  lazy=True, repack=False, template=None, sampling=None,
                  probe_sha256=digest(SOURCE), runner_sha256=digest(Path(__file__)),
                  verify_before_s=time.monotonic() - start)
    upstream = args.brew / "llama.cpp"
    research = args.research
    try:
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            lib = research / "build/bin"
            local = (research / "include", research / "ggml/include", lib, lib / "llama-server")
            brew = (upstream / "include", args.brew / "ggml/include",
                    upstream / "lib", upstream / "bin/llama-server")
            report["control"] = "same libllama" if args.trace else "Homebrew vs local"
            report["reference"], refs = probe(
                "reference", *(local if args.trace else brew), args.models, out, tmp, 3)
            noise = [compare(refs[0], other) for other in refs[1:]]
            report["repeat_noise"] = noise
            report["tolerance"] = max(item["max_abs"] for item in noise)
            report["decision"] = "unstable reference"
            if all(item["top1_agreement"] == 1 for item in noise):
                report["decision"] = "reference ready"
                (out / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
                report["research"], rows = probe(
                    "disabled" if args.trace else "research", *local, args.models, out, tmp, 1)
                result = report["comparison"] = compare(refs[0], rows[0])
                passed = result["max_abs"] <= report["tolerance"] and result["top1_agreement"] == 1
                report["decision"] = "pass" if passed else "reject"
                if args.trace and passed:
                    report["trace_header_sha256"] = digest(SOURCE.with_name("q2_trace.h"))
                    report["trace"], traced = probe(
                        "trace", research / "include", research / "ggml/include",
                        lib, lib / "llama-server", args.models, out, tmp, 1)
                    layers = json.loads((tmp / "trace.f32.json").read_text())
                    (out / "layers.json").write_text(json.dumps(layers, indent=2) + "\n")
                    check = report["trace_comparison"] = compare(rows[0], traced[0])
                    coverage = complete_trace(layers)
                    if not coverage or check["max_abs"] > report["tolerance"] or check["top1_agreement"] != 1:
                        report["decision"] = "reject trace"
                    off, on = (sum(report[key]["runs"][0]["step_s"]) for key in ("research","trace"))
                    report["trace_overhead_fraction"] = on / off - 1
    finally:
        print("Rechecking both shards", flush=True)
        start = time.monotonic()
        verify(args.models)
        report["verify_after_s"] = time.monotonic() - start
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["decision"])
    return int(report["decision"] != "pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true", help="Use one local libllama for baseline, hook OFF and hook ON")
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", type=Path, default=os.environ.get(
        "COZY_MODELS_DIR", "/Volumes/Ext/DevCache/cozycarbonara/models"))
    parser.add_argument("--brew", type=Path, default="/opt/homebrew/opt")
    parser.add_argument("--research", type=Path, default="/Volumes/Ext/DevCache/llama-cpp-research/src")
    raise SystemExit(run(parser.parse_args()))
