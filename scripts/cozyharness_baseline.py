"""Run the CozyHarness direct-chat controls on an already-loaded local model."""

import argparse
import json
import os
import time
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args):
        return None


def measure(opener, endpoint, headers, model, case, prompt, limit, expected):
    settings = {
        "model": model,
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
        "cache_prompt": False,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": limit,
    }
    start = time.monotonic()
    with opener.open(Request(endpoint, json.dumps(settings).encode(), headers), timeout=180) as response:
        payload = json.load(response)
    wall_s = time.monotonic() - start
    choice = payload["choices"][0]
    content = (choice["message"].get("content") or "").strip()
    if isinstance(expected, dict):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            content = None
    usage = payload["usage"]
    timing = payload["timings"]
    return {
        "case": case,
        "model": payload["model"],
        "runtime": payload.get("system_fingerprint"),
        "correct": content == expected and choice["finish_reason"] == "stop" and payload["model"] == model,
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "prompt_tps": timing["prompt_per_second"],
        "decode_tps": timing["predicted_per_second"],
        "wall_s": wall_s,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18100)
    parser.add_argument("--model", default="CozyQwen1.2")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.repeats < 1:
        parser.error("valid port and positive repeat count required")
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get("COZY_HARNESS_TEST_KEY"):
        headers["Authorization"] = "Bearer " + token
    opener = build_opener(ProxyHandler({}), NoRedirect())
    endpoint = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    code = "\n".join(f"assert_eq!(normalize({i}), {i});" for i in range(1, 6))
    cases = (
        ("rust", "Copy these Rust unit test assertions exactly. No fences or explanation.\n" + code, 88, code),
        ("control", 'Return only JSON with key "sum" and the integer result of 17 + 26. No markdown.', 24, {"sum": 43}),
    )
    passed = True
    for repeat in range(args.repeats):
        for case in cases:
            result = measure(opener, endpoint, headers, args.model, *case)
            print(json.dumps({"repeat": repeat + 1, **result}, allow_nan=False), flush=True)
            passed &= result["correct"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
