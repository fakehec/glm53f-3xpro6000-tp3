#!/usr/bin/env python3
"""GLM-5.3-Flash speed probe v3 (tensorfold-native 1.3.5, 3x RTX PRO 6000 Blackwell, TP3).

Usage: glm53_tp3_probe.py RANK0_LOG OUT_JSON [BASE_URL]
Speed only: run glm53_quality.py first. A fast engine that answers wrong passes this probe (v2 did exactly that).
Every reply's text is kept in the output so that it can be read.

Clean-run protocol: launched detached; the operator session stays idle while it runs.
Numbers come from the engine's own per-request log lines (rank0.log `done <id> ... ttft= decode= tok/s= accepted=`),
matched by completion id; wall-clock cross-check kept per request.
"""
import json, random, re, sys, time, urllib.request, concurrent.futures as cf, os

BASE = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8020"
MODEL = "GLM-5.3-Flash"
LOG, OUT = sys.argv[1], sys.argv[2]
WORDS = ("the quick brown fox jumps over a lazy dog while silicon tensors stream through three blackwell "
         "gpus and the kernel scheduler balances attention heads across ranks with nccl rings pinned host "
         "memory and fp8 kv pages recycled by the allocator every cycle of the steady clock source").split()

def engine_line(cid, since_off):
    # read log once per call from the size at start; cheap enough
    with open(LOG, "rb") as f:
        f.seek(since_off); tail = f.read().decode(errors="replace")
    for line in tail.splitlines():
        if cid in line and "done" in line:
            def g(pat):
                m = re.search(pat, line)
                return m.group(1) if m else None
            return {"logline": line.strip(),
                    "prompt": g(r"prompt=(\d+)"), "cached": g(r"cached=(\d+)"),
                    "ttft": g(r"ttft=([\d.]+)"), "decode_s": g(r"decode=([\d.]+)"),
                    "out_tokens": g(r"tokens=(\d+)"), "accepted": g(r"accepted=(\d+)/(\d+)"),
                    "engine_tps": g(r"tok/s=([\d.]+)")}
    return None

def mark():
    return os.path.getsize(LOG)

def req(payload, timeout=900, path="/v1/completions"):
    r = urllib.request.Request(BASE + path,
                               data=json.dumps(payload).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return body, time.perf_counter() - t0

def make_prompt(n_tokens, seed):
    rng = random.Random(seed)
    words = [rng.choice(WORDS) for _ in range(int(n_tokens / 1.30) + 64)]
    return "Report %d. " % seed + " ".join(x if i % 17 else x.title() for i, x in enumerate(words))

def prefill_once(n, seed, off):
    p = make_prompt(n, seed)
    body, wall = req({"model": MODEL, "prompt": p, "max_tokens": 2, "temperature": 0.0})
    time.sleep(0.4)
    e = engine_line(body["id"], off) or {}
    u = body["usage"]
    return {"target": n, "prompt_tokens": u["prompt_tokens"], "cached": u["prompt_tokens_details"]["cached_tokens"],
            "wall_s": round(wall, 3), "engine": e}

PROSE = ("Write a long plain-prose story about a lighthouse keeper.",
         "Explain in detail how a diesel engine works.",
         "Write an essay about the history of operating systems.",
         "Describe a week in the life of a market town in 1890.")
CODE = ("Write a Python module implementing a red-black tree with insert, delete and an iterator, with comments.",
        "Write a Python class for an LRU cache with unit tests.",
        "Write a C program that parses a CSV file and prints the sum of each column.",
        "Write a JavaScript function library for 2D vectors, with examples.")

def chat(p, n_out):
    # The chat endpoint, not /v1/completions: without the chat template the model repeats a line of the prompt, the
    # drafter guesses all of it, and the decode rate comes out about twice what real text gets.
    return req({"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": n_out, "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False}}, path="/v1/chat/completions")

def decode_once(kind, p, n_out, off):
    body, wall = chat(p, n_out)
    time.sleep(0.4)
    e = engine_line(body["id"], off) or {}
    u = body["usage"]
    return {"kind": kind, "prompt": p, "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
            "wall_s": round(wall, 3), "e2e_tok_s": round(u["completion_tokens"] / wall, 1), "engine": e,
            "text": body["choices"][0]["message"]["content"]}

def conc_once(p, off):
    body, wall = chat(p, 512)
    time.sleep(0.4)
    return {"wall_s": round(wall, 3), "ct": body["usage"]["completion_tokens"], "text": body["choices"][0]["message"]["content"],
            "engine": engine_line(body["id"], off) or {}}

def main():
    out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "engine": "tensorfold-native 1.3.5", "topology": "3x RTX PRO 6000 Blackwell Max-Q, TP3",
           "note": "idle-engine run; numbers from engine rank0.log per-request lines"}
    req({"model": MODEL, "prompt": "warmup %d" % time.time(), "max_tokens": 8, "temperature": 0.0})
    time.sleep(1)

    pre = []
    for n in (4096, 16384, 65536):
        for k in (1, 2, 3):
            pre.append(prefill_once(n, 977 * k + n + int(time.time()), mark()))
    out["prefill"] = pre

    dec = []
    for kind, prompts in (("prose", PROSE), ("code", CODE)):
        for p in prompts:
            dec.append(decode_once(kind, p, 512, mark()))
    out["decode"] = dec

    for n in (4, 8):
        conc = []
        for rep in range(3):
            t0 = time.perf_counter()
            with cf.ThreadPoolExecutor(n) as ex:
                res = list(ex.map(lambda p: conc_once(p, mark()), (PROSE + CODE)[:n] if n == 8 else PROSE))
            wall = time.perf_counter() - t0 - 0.4  # conc_once's own pause for the log line
            conc.append({"wall_s": round(wall, 3), "total_tokens": sum(r["ct"] for r in res),
                         "aggregate_tok_s": round(sum(r["ct"] for r in res) / wall, 1),
                         "per_req": [{k: v for k, v in r.items() if k != "engine"} for r in res],
                         "engines": [r["engine"].get("engine_tps") for r in res]})
        out["conc%d" % n] = conc

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("WROTE", OUT)

if __name__ == "__main__":
    main()
