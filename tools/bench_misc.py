#!/usr/bin/env python3
"""Timings for /v1/speak (first audio byte, whole text), /v1/embed and /v1/faces against a Compass instance.
usage: tools/bench_misc.py <photo.jpg> [...]"""
import base64, json, os, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = dict(l.strip().split("=", 1) for l in open(os.path.join(ROOT, ".dev", "tokens.env")) if "=" in l)
URL, TOK = E["COMPASS_URL"], E["HARBOUR_COMPASS_TOKEN"]


def req(path, body, ctype="application/json", prio="now"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    return urllib.request.Request(URL + path, data, {"Content-Type": ctype, "Authorization": "Bearer " + TOK, "X-Priority": prio})


TEXT = ("The council voted on Tuesday to rebuild the old swimming pool. Work starts in March and should take about a year. "
        "Until then, swimmers can use the pool in the next town, which has extended its opening hours. "
        "The project costs eleven million euros, a third more than planned last spring.")
for fmt in ("opus", "mp3"):
    t0 = time.time()
    r = urllib.request.urlopen(req("/v1/speak", {"text": TEXT + f" ({fmt} {t0})", "voice": "en-charles", "format": fmt}))
    first = None
    n = 0
    while True:
        b = r.read(512)
        if not b:
            break
        if first is None:
            first = time.time() - t0
        n += len(b)
    print(f"speak {fmt}: first audio byte {first*1000:.0f} ms, all {(time.time()-t0)*1000:.0f} ms, {n} bytes, {len(TEXT)} chars")
t0 = time.time()
r = json.load(urllib.request.urlopen(req("/v1/speak?alignment=1", {"text": TEXT, "voice": "en-george", "format": "mp3"})))
print(f"speak alignment: {(time.time()-t0)*1000:.0f} ms, duration {r['duration_ms']} ms, {len(r['sentences'])} sentences, first {r['sentences'][0]}")
t0 = time.time()
r = urllib.request.urlopen(req("/v1/speak", {"text": TEXT, "voice": "en-george", "format": "mp3"}))
print(f"speak cached: {(time.time()-t0)*1000:.0f} ms, duration header {r.headers.get('X-Compass-Duration-Ms')}")

texts = [f"passage: sample paragraph number {i} about cooking, travel and the weather in the Netherlands." for i in range(16)]
t0 = time.time()
r = json.load(urllib.request.urlopen(req("/v1/embed", {"space": "text", "texts": texts, "cache": False})))
print(f"embed text 16: {(time.time()-t0)*1000:.0f} ms dims {r['dims']}")
t0 = time.time()
r = json.load(urllib.request.urlopen(req("/v1/embed", {"space": "text", "mode": "query", "texts": ["fietsen in de regen"], "cache": False})))
print(f"embed text 1 query: {(time.time()-t0)*1000:.0f} ms")
for f in sys.argv[1:3]:
    img = open(f, "rb").read()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req("/v1/embed", {"space": "image", "images": [base64.b64encode(img).decode()], "cache": False})))
    print(f"embed image ({len(img)//1024} KB): {(time.time()-t0)*1000:.0f} ms dims {r['dims']}")
for q in ["a dog on the beach", "een hond op het strand"]:
    t0 = time.time()
    json.load(urllib.request.urlopen(req("/v1/embed", {"space": "image", "texts": [q], "cache": False})))
    print(f"embed image-space text query: {(time.time()-t0)*1000:.0f} ms")
for f in sys.argv[1:]:
    img = open(f, "rb").read()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req("/v1/faces?cache=0&image_embedding=1", img, "image/jpeg", "later")))
    t1 = time.time()
    json.load(urllib.request.urlopen(req("/v1/faces?cache=0", img, "image/jpeg", "later")))
    print(f"faces {os.path.basename(f)} {r['width']}x{r['height']}: {len(r['faces'])} faces, {(t2:=time.time()) - t1:.2f} s faces only, {t1-t0:.2f} s with image embedding")
