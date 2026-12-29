#!/usr/bin/env python3
"""GLM-5.3-Flash answer checks: run this before any speed probe. Python standard library only.

Usage: glm53_quality.py [BASE_URL]
Short questions one at a time and 12 at once, a number hidden in a long text (8 texts at once), and reasoning questions.
Temperature 0. Exits 1 if any answer is wrong; the wrong ones are printed.
"""
import json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8020"
WORDS = "river engine table silver mountain quiet signal harbor copper window market orange planet".split()
digits = lambda c: "".join(x for x in c if x not in " .,")
SHORT = [
    ("What is 347 * 29? Answer with the number only.", lambda c: "10063" in digits(c)),
    ("Is 7 a prime number? Answer yes or no only.", lambda c: c.strip().lower().startswith("yes")),
    ("I have 58 screws and use 19. How many are left? Number only.", lambda c: "39" in c),
    ('Return only JSON: {"city": ..., "country": ...} for Lyon.', lambda c: "Lyon" in c and "France" in c),
    ("Translate into Spanish: 'the dog sleeps in the kitchen'. Translation only.", lambda c: "perro" in c.lower() and "cocina" in c.lower()),
    ("What is the capital of Portugal? One word.", lambda c: "lisbon" in c.lower()),
]
REASON = [
    ("A train leaves at 9:40 and takes 2 h 35 min. When does it arrive? Answer with the time only.", "12:15"),
    ("What is 1234 * 87? Number only.", "107358"),
    ("3 workers take 8 days. How many days do 4 workers take at the same pace? Number only.", "6"),
]


def ask(text, max_tokens, think=False):
    body = {"model": "GLM-5.3-Flash", "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": think}}
    q = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(q, timeout=300))["choices"][0]["message"].get("content") or ""
    except Exception as e:
        return "ERROR %s" % e


def short(j):
    c = ask(j[0], 60)
    return j[1](c), j[0], c


def needle(k):
    r = random.Random(time.time_ns() + k)
    key, n = str(r.randrange(10**6, 10**7)), (2000, 6000, 12000, 30000)[k % 4]
    w = [r.choice(WORDS) + str(r.randrange(100)) for _ in range(n)]
    w.insert(int(n * (0.15 + 0.2 * (k % 4))), "\nThe secret warehouse key is %s.\n" % key)
    c = ask(" ".join(w) + "\n\nWhat is the secret warehouse key? Answer with the number only.", 40)
    return key in digits(c), "key %s in %d words" % (key, n), c


def reason(j):
    c = ask(j[0], 3000, True)
    return j[1] in c.replace(",", ""), j[0], c


def report(name, res):
    print("%-28s %d/%d" % (name, sum(r[0] for r in res), len(res)), flush=True)
    for _, q, c in [r for r in res if not r[0]]:
        print("   WRONG %r -> %r" % (q[:80], c[:120]))
    return all(r[0] for r in res)


ok = report("short, one at a time", [short(j) for _ in range(5) for j in SHORT])
with ThreadPoolExecutor(12) as ex:
    ok &= report("short, 12 at once", list(ex.map(short, SHORT * 8)))
with ThreadPoolExecutor(8) as ex:
    ok &= report("needle, 8 texts at once", list(ex.map(needle, range(12))))
with ThreadPoolExecutor(6) as ex:
    ok &= report("reasoning", list(ex.map(reason, REASON * 3)))
sys.exit(not ok)
