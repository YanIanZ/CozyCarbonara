"""G3 Qwen4 forced-choice baseline. Requires the pinned CPU pair/a build."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from q1_matched import digest, provenance, verify, SHARDS
from train_unified import rate

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures/anchor/choices-v1.json"


def run(source, models, output):
    source = source.resolve()
    libs = source / "build/bin"
    build = provenance(source, libs, source / "build/CMakeCache.txt")
    code = ROOT / "native/anchor_choices.cpp"
    if digest(FIXTURE) != "7855c9e3e2a6920d4489a4e031a6734b8731ad032bf158a76d6e0e1910eb85e8":
        raise ValueError("choice suite changed")
    cases = json.loads(FIXTURE.read_text())
    prompts = [f"{text}\tA. {a}\tB. {b}\t" + ("Jawaban:" if lang=="id" else "Answer:")
               for lang, _, text, a, b, _ in cases]
    output.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"choices"
        subprocess.run(["c++", "-std=c++17", "-O2", "-I", source/"include", "-I", source/"ggml/include",
                        "-L", libs, f"-Wl,-rpath,{libs}", code, "-lllama", "-o", exe], check=True)
        verify(models)
        try:
            with (output/"backend.log").open("w") as log:
                lines = subprocess.check_output([exe, models/next(iter(SHARDS))], text=True, timeout=900,
                    input="\n".join(prompts)+"\n", stderr=log, env={"PATH": os.environ["PATH"],
                    "DYLD_LIBRARY_PATH": str(libs), "LD_LIBRARY_PATH": str(libs)}).splitlines()
        finally:
            verify(models)
        scores = []
        for (lang, category, *_, expected), line in zip(cases, lines, strict=True):
            n, a, b, prediction, seconds = line.split()
            scores.append(dict(lang=lang, category=category, tokens=int(n), prefill_s=float(seconds),
                               selected=prediction, correct=prediction==expected))
        report = dict(scope="Qwen4 UD-IQ2_XXS plain completion forced A/B", revision=build["declared_source_revision"],
                      libraries=build["libraries_sha256"], probe_sha256=digest(exe), code_sha256=digest(code),
                      suite_sha256=digest(FIXTURE), token_ids=[int(a),int(b)], batch=128, threads=4,
                      verified_before_and_after=SHARDS, scores=scores,
                      success=rate(sum(s["correct"] for s in scores), len(scores)))
        (output/"choices.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source","models","output"):
        p.add_argument("--"+key, type=Path, required=True)
    run(**vars(p.parse_args()))
