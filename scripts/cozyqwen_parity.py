"""Compare the pinned Qwen4 graph with CozyQwen v1 and its independent research toggles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from q1_compare import SOURCE, SHARDS, compare, digest, read_rows

TOKENS = [248045, 872, 198, 248044, 9707, 9707, 9707]
FIXTURES = {
    "eos": (TOKENS, 2),
    "qsa": ([248045, 872, 198, 9707, 872, 198, 248044, 9707, 198, 872, 9707, 198, 9707], 10),
}
VARIANTS = ("engram", "delta", "attention", "moe", "latent", "residual")
EXACT = {"engram", "delta"}


def compile_probe(backend, executable):
    lib = backend / "build/bin"
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", backend / "include", "-I",
                    backend / "ggml/include", "-L", lib, f"-Wl,-rpath,{lib}",
                    SOURCE, "-lllama", "-o", executable], check=True)


def run_probe(exe, model, out, temp, label, variant=None, upstream_lib=None, metadata_only=False,
              reserve_graphs=False, fixture="eos"):
    tokens, prefill = FIXTURES[fixture]
    raw = temp / f"{label}.f32"
    env = os.environ.copy()
    env.pop("COZY_Q1_VARIANT", None)
    env.pop("COZY_Q1_METADATA_ONLY", None)
    env.pop("COZY_Q1_RESERVE_GRAPHS", None)
    env["COZY_Q1_PREFILL"] = str(prefill)
    if metadata_only:
        env["COZY_Q1_METADATA_ONLY"] = "1"
    if reserve_graphs:
        env["COZY_Q1_RESERVE_GRAPHS"] = "1"
    if variant:
        env["COZY_Q1_VARIANT"] = variant
    if upstream_lib:
        env["DYLD_LIBRARY_PATH" if os.uname().sysname == "Darwin" else "LD_LIBRARY_PATH"] = str(upstream_lib)
    log = out / f"{label}.log"
    print(label, flush=True)
    with log.open("w") as err:
        call = subprocess.run([exe, model, raw, "1", *map(str, tokens)],
                              stdout=subprocess.PIPE, stderr=err, env=env, timeout=360)
    if variant == "invalid-schema":
        if call.returncode != 3 or "unsupported CozyQwen schema version or base architecture" not in log.read_text():
            raise ValueError("unsupported schema was not rejected by the model loader")
        return {"rejected": True}, None
    call.check_returncode()
    info = json.loads(call.stdout)
    if metadata_only:
        return info, None
    info["logits_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    rows = read_rows(raw, info["vocab"], 1, steps=len(tokens) - prefill + 1)[0]
    return info, rows


def run(args):
    model_manifest = json.loads((args.package / "manifest.json").read_text())
    defaults = {"engram_incremental": False, "attention_budget": 0, "delta_joint_norm": False,
                "moe_budget": 0, "latent_blend_percent": 0, "residual_ffn_percent": 100}
    if (model_manifest["schema_version"] != 1 or model_manifest["architecture"] != "cozyqwen"
            or any(model_manifest.get(key, value) != value for key, value in defaults.items())):
        raise ValueError("use a version 1 package with experiments disabled")
    original = args.models / next(iter(SHARDS))
    candidate = args.package / model_manifest["shards"][0]["file"]
    args.output.mkdir(parents=True, exist_ok=False)
    tokens, prefill = FIXTURES[args.fixture]
    lib_dir = args.backend / "build/bin"
    library_name = "libllama.dylib" if platform.system() == "Darwin" else "libllama.so"
    report = {"fixture": args.fixture, "tokens": tokens, "prefill_tokens": prefill,
              "threads": 4, "batch": 16, "context": 2048,
              "backend_base": model_manifest["backend_base"],
              "architecture_patch_sha256": digest(SOURCE.parent.parent / "native/cozyqwen-v1.patch"),
              "libllama_sha256": digest(lib_dir / library_name),
              "platform": f"{platform.system()} {platform.machine()}",
              "package_manifest": model_manifest, "metadata_only": args.metadata_only,
              "reserve_graphs": args.reserve_graphs, "runs": {}}

    def record(name, info):
        report["runs"][name] = info
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        exe = temp / "probe"
        compile_probe(args.backend, exe)
        if args.metadata_only:
            probes = [("qwen4-control", original, None), ("cozyqwen-control", candidate, None),
                      ("invalid-schema", candidate, "invalid-schema")]
            probes.extend((variant, candidate, variant) for variant in args.variant or VARIANTS)
            for label, model, variant in probes:
                info, _ = run_probe(exe, model, args.output, temp, label, variant, metadata_only=True,
                                    reserve_graphs=args.reserve_graphs)
                record(label, info)
                if label == "invalid-schema":
                    continue
                expected = ("qwen4exp", "") if model == original else ("cozyqwen", "1")
                if ((info["architecture"], info["schema"]) != expected
                        or (info["context"], info["trunk_layers"], info["mtp_layers"])
                        != (1048576, 40, 1)):
                    raise ValueError("unexpected architecture, schema, or MTP layout")
            return
        base, reference = run_probe(exe, original, args.output, temp, "qwen4-control", fixture=args.fixture)
        record("qwen4-control", base)
        if base["architecture"] != "qwen4exp":
            raise ValueError("Qwen4 control loaded the wrong architecture")
        if args.upstream_lib:
            info, rows = run_probe(exe, original, args.output, temp, "qwen4-upstream",
                                   upstream_lib=args.upstream_lib, fixture=args.fixture)
            info["comparison"] = compare(reference, rows)
            record("qwen4-upstream", info)
            if info["logits_sha256"] != base["logits_sha256"]:
                raise ValueError("unmodified upstream logits differ from the Qwen4 control")
        info, rows = run_probe(exe, candidate, args.output, temp, "cozyqwen-control", fixture=args.fixture)
        info["comparison"] = compare(reference, rows)
        record("cozyqwen-control", info)
        if (info["architecture"], info["schema"], info["logits_sha256"]) != (
                "cozyqwen", "1", base["logits_sha256"]):
            raise ValueError("disabled CozyQwen graph did not reproduce the Qwen4 control")
        info, _ = run_probe(exe, candidate, args.output, temp, "invalid-schema", "invalid-schema")
        record("invalid-schema", info)
        failures = []
        changed = {"moe", "latent", "residual"}
        if args.fixture == "qsa":
            changed.add("attention")
        for variant in args.variant or VARIANTS:
            try:
                info, rows = run_probe(exe, candidate, args.output, temp, variant, variant, fixture=args.fixture)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                record(variant, {"error": type(error).__name__,
                                 "exit_code": getattr(error, "returncode", None)})
                failures.append(variant)
                continue
            info["comparison"] = compare(reference, rows)
            info["bit_exact"] = info["logits_sha256"] == base["logits_sha256"]
            record(variant, info)
            if ((variant in EXACT and not info["bit_exact"])
                    or (variant in changed and info["bit_exact"])):
                failures.append(variant)
        if failures:
            raise ValueError("variant checks failed: " + ", ".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream-lib", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--reserve-graphs", action="store_true")
    parser.add_argument("--variant", action="append", choices=VARIANTS)
    parser.add_argument("--fixture", choices=FIXTURES, default="eos")
    args = parser.parse_args()
    if args.reserve_graphs and not args.metadata_only:
        parser.error("--reserve-graphs requires --metadata-only")
    run(args)
