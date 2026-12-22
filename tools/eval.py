#!/usr/bin/env python3
"""Runs every text task on realistic samples against a Compass instance and saves outputs and timings.

usage: tools/eval.py [--label NAME] [--only task,task] [--cases id,id] [--stream] [--priority later|now]
Reads COMPASS_URL and a token from .dev/tokens.env. Results: .dev/eval/<label>.json, a compact print for reading.

The cases of testdata/fixtures.json always run. The article cases (summary, cover, section, digest, translate) need a
corpus of real articles, which is not in the repository. Set COMPASS_BENCH_DIR to a folder with:
  data/corpus.json         [{"id": "a01", "feed": "...", "title": "...", "text": "..."}, ...], ids a01 to a36
  results/summaries.json   [{"id": "a01", "json": {"dek": "..."}}, ...]
"""
import argparse, base64, json, os, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.environ.get("COMPASS_BENCH_DIR", "")


def env():
    e = {}
    for line in open(os.path.join(ROOT, ".dev", "tokens.env")):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            e[k] = v
    return e


def call(url, token, task, inp, priority, stream):
    body = json.dumps({"input": inp, "cache": False, "stream": stream}).encode()
    req = urllib.request.Request(f"{url}/v1/text/{task}", body, {"Content-Type": "application/json",
                                 "Authorization": "Bearer " + token, "X-Priority": priority})
    t0 = time.time()
    first = None
    try:
        resp = urllib.request.urlopen(req, timeout=1800)
    except urllib.error.HTTPError as e:
        return {"error": f"{e.code} {e.read()[:300].decode()}", "wall_ms": int((time.time() - t0) * 1000)}
    if not stream:
        r = json.load(resp)
        r["wall_ms"] = int((time.time() - t0) * 1000)
        return r
    ev, out, deltas = None, None, []
    for raw in resp:
        line = raw.decode().rstrip("\n")
        if line.startswith("event: "):
            ev = line[7:]
        elif line.startswith("data: "):
            d = json.loads(line[6:])
            if ev == "delta":
                if first is None:
                    first = time.time() - t0
                deltas.append(d["text"])
            elif ev == "done":
                out = d
            elif ev == "error":
                out = {"error": d}
    out = out or {"error": "no done event"}
    out["wall_ms"] = int((time.time() - t0) * 1000)
    out["first_delta_ms"] = int(first * 1000) if first else None
    out["streamed"] = "".join(deltas)
    return out


def bench_file(*parts):
    path = os.path.join(BENCH, *parts)
    if not os.path.isfile(path):
        sys.exit(f"eval: {path} does not exist; COMPASS_BENCH_DIR must hold the article corpus (see the top of tools/eval.py)")
    return json.load(open(path))


def lighthouse_cases():
    if not BENCH:
        print("eval: COMPASS_BENCH_DIR is not set, so the article cases are skipped", file=sys.stderr)
        return []
    corpus = {a["id"]: a for a in bench_file("data", "corpus.json")}
    sums = {s["id"]: s["json"] for s in bench_file("results", "summaries.json") if s.get("json")}
    cases = []
    for i in ["a01", "a05", "a08", "a12", "a17", "a27", "a35"]:
        a = corpus[i]
        cases.append({"id": f"summary-{i}", "task": ["summary"], "input": {"title": a["title"], "text": a["text"]},
                      "check": f"{a['feed']}: {a['title']}"})
    ids = [i for i in corpus if i in sums]
    stories = [{"n": k + 1, "title": corpus[i]["title"], "dek": sums[i]["dek"], "source": corpus[i]["feed"],
                "facts": sums[i].get("points", [])} for k, i in enumerate(ids)]
    cases.append({"id": "cover-36", "task": ["cover"], "input": {"date": "2026-12-13", "lang": "en", "stories": stories},
                  "check": "2 or 3 paragraphs that cite the right stories, English, nothing invented or said twice"})
    news = [s for s in stories if s["source"] in ("NOS Nieuws", "BBC World")]
    cases.append({"id": "section-news", "task": ["section"], "input": {"heading": "Nieuws", "lang": "nl", "stories": [
        {"n": s["n"], "title": s["title"], "dek": s["dek"]} for s in news]}, "check": "Dutch intro from given facts; all numbers"})
    dig = [dict(s, date="2026-12-%02d" % (8 + k % 5)) for k, s in enumerate(stories[:24])]
    cases.append({"id": "digest-24", "task": ["digest"], "input": {"from": "2026-12-08", "to": "2026-12-13", "lang": "nl", "stories": dig},
                  "check": "≤5 Dutch lines citing stories"})
    for i, to in [("a02", "en"), ("a20", "nl")]:
        a = corpus[i]
        text = "\n\n".join(p for p in a["text"].split("\n") if p.strip())
        cases.append({"id": f"translate-{i}-{to}", "task": ["translate"], "input": {"text": text, "to": to},
                      "check": f"same paragraph count ({text.count(chr(10)*2)+1}), faithful"})
    return cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="run")
    p.add_argument("--only", default="")
    p.add_argument("--cases", default="")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--priority", default="later")
    a = p.parse_args()
    e = env()
    url, token = e["COMPASS_URL"], e["LIGHTHOUSE_COMPASS_TOKEN"]
    fixtures = json.load(open(os.path.join(ROOT, "testdata", "fixtures.json")))
    cases = lighthouse_cases() + fixtures
    only = set(filter(None, a.only.split(",")))
    pick = set(filter(None, a.cases.split(",")))
    results = []
    for c in cases:
        if pick and c["id"] not in pick:
            continue
        for task in c["task"]:
            if only and task not in only:
                continue
            inp = dict(c["input"])
            if "image_file" in inp:
                inp["image"] = base64.b64encode(open(os.path.join(ROOT, "testdata", inp.pop("image_file")), "rb").read()).decode()
            r = call(url, token, task, inp, a.priority, a.stream)
            r.update({"case": c["id"], "task_name": task, "check": c.get("check", "")})
            results.append(r)
            out = r.get("output", r.get("error"))
            fd = f" first {r['first_delta_ms']} ms" if r.get("first_delta_ms") else ""
            print(f"\n## {c['id']} / {task}  {r.get('ms', '-')} ms (wall {r['wall_ms']}{fd})\n   expect: {c.get('check','')}")
            print("   " + json.dumps(out, ensure_ascii=False)[:1500])
            sys.stdout.flush()
    os.makedirs(os.path.join(ROOT, ".dev", "eval"), exist_ok=True)
    json.dump(results, open(os.path.join(ROOT, ".dev", "eval", a.label + ".json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
