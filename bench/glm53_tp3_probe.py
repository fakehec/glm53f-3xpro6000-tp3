#!/usr/bin/env python3
"""GLM-5.3-Flash serving probe v2 (tensorfold-native 1.3.5, 3x RTX PRO 6000 Blackwell, TP3).

Clean-run protocol: launched detached; the operator session stays idle while it runs.
Numbers come from the engine's own per-request log lines (rank0.log `done <id> ... ttft= decode= tok/s= accepted=`),
matched by completion id; wall-clock cross-check kept per request.
"""
import json, random, re, time, urllib.request, concurrent.futures as cf, os

BASE = "http://127.0.0.1:8020"
MODEL = "GLM-5.3-Flash"
LOG = "/mnt/nvme/glm53-mia/src/logs/run-20261228T133710Z-4699-1/rank0.log"
OUT = "/tmp/glm53_bench2.json"
WORDS = ("the quick brown fox jumps over a lazy dog while silicon tensors stream through three blackwell "
         "gpus and the kernel scheduler balances attention heads across ranks with nccl rings pinned host "
         "memory and fp8 kv pages recycled by the allocator every cycle of the steady clock source").split()
FIELD = re.compile(r"(prompt|cached|ttft|decode|elapsed|queued)=([\d.]+)|tokens=(\d+)|accepted=(\d+)/(\d+)|tok/s=([\d.]+)")

def engine_line(cid, since_off):
    # read log once per call from the size at start; cheap enough
    with open(LOG, "rb") as f:
        f.seek(since_off); tail = f.read().decode(errors="replace")
    for line in tail.splitlines():
        if cid in line and "done" in line:
            d = {}
            for k, v, t, a, b, tps in FIELD.findall(line):
                pass
            # simpler: regex each field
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

def req(payload, timeout=900):
    r = urllib.request.Request(BASE + "/v1/completions",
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

def decode_once(kind, seed, n_out, off):
    if kind == "prose":
        p = ("Write a flowing technical essay about the history of operating systems, memory hierarchies "
             "and scheduling. Be verbose and literary. Do not stop early; keep writing until the limit. Seed %d." % seed)
    else:
        p = ("Write a long Python module implementing a Red-Black tree with insert, delete, and an iterator, "
             "plus extensive demo code and comments. Only code. Do not stop early. Variant %d." % seed)
    body, wall = req({"model": MODEL, "prompt": p, "max_tokens": n_out, "temperature": 0.0})
    time.sleep(0.4)
    e = engine_line(body["id"], off) or {}
    u = body["usage"]
    return {"kind": kind, "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
            "wall_s": round(wall, 3), "e2e_tok_s": round(u["completion_tokens"] / wall, 1), "engine": e}

def conc_once(i, off):
    p = ("Explanation %d: describe in detail how a modern GPU scheduler overlaps copy engines with compute "
         "queues, including events, fences and device-side launches. Keep writing until the token limit." % i)
    body, wall = req({"model": MODEL, "prompt": p, "max_tokens": 384, "temperature": 0.0})
    time.sleep(0.4)
    return {"wall_s": round(wall, 3), "ct": body["usage"]["completion_tokens"],
            "engine": engine_line(body["id"], off) or {}}

def main():
    out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "engine": "tensorfold-native 1.3.5", "topology": "3x RTX PRO 6000 Blackwell Max-Q, TP3",
           "note": "idle-engine run; numbers from engine rank0.log per-request lines"}
    req({"model": MODEL, "prompt": "warmup %d" % time.time(), "max_tokens": 8, "temperature": 0.0})
    time.sleep(1)

    off = mark()
    pre = []
    for n in (4096, 16384, 65536):
        for k in (1, 2, 3):
            pre.append(prefill_once(n, 977 * k + n, mark() if k == 1 else None or mark()))
    # re-match with correct offsets: simpler, recompute per call already uses current size; ok
    out["prefill"] = pre

    dec = []
    for kind in ("prose", "code"):
        for i in range(4):
            dec.append(decode_once(kind, 5500 + 17 * i, 512, mark()))
    out["decode"] = dec

    conc = []
    for rep in range(3):
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(4) as ex:
            res = list(ex.map(lambda i: conc_once(i, mark()), range(4)))
        wall = time.perf_counter() - t0
        conc.append({"wall_s": round(wall, 3), "total_tokens": sum(r["ct"] for r in res),
                     "aggregate_tok_s": round(sum(r["ct"] for r in res) / wall, 1),
                     "per_req": [{k: v for k, v in r.items() if k != "engine"} for r in res],
                     "engines": [r["engine"].get("engine_tps") for r in res]})
    out["conc4"] = conc

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("WROTE", OUT)

if __name__ == "__main__":
    main()
