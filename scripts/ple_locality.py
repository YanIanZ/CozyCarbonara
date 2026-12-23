"""Q4 offline PLE row locality. Reads GGUF metadata only. No I/O speed claim."""
import argparse
from collections import Counter
import hashlib
import json
import mmap
from pathlib import Path
import struct

from cozyqwen_gguf import Reader, inspect_shard, scalar, UINT32, ARRAY
from q1_matched import FIXTURES, SHARDS


def metadata(data):
    kv = inspect_shard(data)[0]
    def array(key, n):
        kind, start, end = kv["qwen4exp.ple." + key]
        reader = Reader(data, start)
        if kind != ARRAY or reader.unpack("IQ") != (10, n) or end-start != 12 + n*8:
            raise ValueError("unexpected PLE parameter shape")
        return reader.unpack("Q"*n)
    for key, expected in (("ngram_size", 3), ("heads_per_ngram", 8), ("eos_token_id", 248044)):
        if scalar(data, kv, "qwen4exp.ple."+key, UINT32) != expected:
            raise ValueError("unsupported PLE configuration")
    sizes, offsets = array("head_vocab_sizes",16), array("head_offsets",16)
    if sum(sizes) != 160003086 or any(o != sum(sizes[:i]) for i,o in enumerate(offsets)):
        raise ValueError("invalid head range")
    return array("layer_multipliers",3), sizes, offsets


def lookup(tokens, params, previous=()):
    multipliers, sizes, offsets = params
    eos = 248044
    history = list(previous)
    for token in tokens:
        ctx = [token] + (history[::-1] + [eos, eos])[:2]
        mix = token * multipliers[0]
        for n in (2, 3):
            mix ^= ctx[n-1] * multipliers[n-1]
            mix &= (1 << 64)-1
            for h in range((n-2)*8, (n-1)*8):
                yield offsets[h] + mix % sizes[h], tuple(ctx[:n])
        history = [] if token == eos else (history+[token])[-2:]


def summarize(tokens, params):
    rows = list(lookup(tokens, params))
    counts = Counter(i for i,_ in rows)
    digest = hashlib.sha256(b"".join(struct.pack("<I",i) for i,_ in rows)).hexdigest()
    return dict(requests=len(rows), unique_rows=len(counts), repeats=len(rows)-len(counts),
                distinct_context_collisions=len(set(rows))-len(counts), ordered_ids_sha256=digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    args = p.parse_args()
    with (args.models/next(iter(SHARDS))).open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        params = metadata(data)
    print(json.dumps({k:summarize(tokens,params) for k,(tokens,_) in FIXTURES.items()}, indent=2))
