"""Exercise 128K, 256K or 512K via local HTTP using generated records and three exact lookups."""
import argparse
import http.client
import json
import random
import re
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
secret = (root / ".local/api/key").read_text().strip()
corpus = json.loads((root / "perf/fixtures/inventory-zh.json").read_text(encoding="utf-8"))


def query(groups, seed, followup=False):
    rng = random.Random(seed)
    codes = [f"{rng.choice('ABCDEF')}{rng.randrange(10000, 99999)}" for _ in range(3)]
    # Keep the original multilingual benchmark byte-identical across all window sizes.
    places, goods = corpus["places"], corpus["goods"]
    records = [corpus["title"].format(seed=seed)]
    for part in range(4):
        for _ in range(groups):
            a, b = rng.sample(places, 2)
            records.append(corpus["transfer"].format(
                day=rng.randint(10, 28), source=a, destination=b,
                item=rng.choice(goods), quantity=rng.randint(100, 999)))
            records.append(corpus["stock"].format(
                place=rng.choice(places), item=rng.choice(goods),
                quantity=rng.randint(100, 999), day=rng.randint(10, 28)))
        if part < 3:
            records.append(corpus["handoff"].format(ordinal=corpus["ordinals"][part], code=codes[part]))
    # Put the first code close to the beginning.
    records.insert(1, records.pop(1 + groups * 2))
    records.append(corpus["question"])
    messages = [dict(role="user", content="\n".join(records))]
    if followup:
        messages.extend([dict(role="assistant", content=",".join(codes)),
                         dict(role="user", content=corpus["followup"])])
    body = dict(model="serina", messages=messages,
                temperature=0, max_tokens=64, stream=True, stream_options={"include_usage": True})
    conn = http.client.HTTPConnection("127.0.0.1", 8787, timeout=600)
    start = time.monotonic()
    conn.request("POST", "/v1/chat/completions", json.dumps(body, ensure_ascii=False).encode(),
                 {"Content-Type": "application/json", "Authorization": "Bearer " + secret})
    r = conn.getresponse()
    if r.status != 200:
        raise RuntimeError((r.status, r.read(360)))
    answer, usage, first, done = [], None, None, False
    keepalives = 0
    for line in r:
        if line.startswith(b":"):
            keepalives += 1
        if not line.startswith(b"data:"):
            continue
        raw = line[5:].strip()
        if raw == b"[DONE]":
            done = True
            break
        event = json.loads(raw)
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            piece = choice["delta"].get("content")
            if piece:
                first = first or time.monotonic()
                answer.append(piece)
    conn.close()
    assert usage and done and first
    text = "".join(answer)
    passed = text.strip() == str(seed) if followup else re.findall(r'[A-F][0-9]{5}', text) == codes
    print(json.dumps(dict(groups=groups, prompt=usage["prompt_tokens"], generated=usage["completion_tokens"],
                          ttft_s=round(first - start, 3), elapsed_s=round(time.monotonic() - start, 3),
                          cached=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
                          keepalives=keepalives, expected=seed if followup else codes, answer=text, matched=passed), ensure_ascii=False), flush=True)
    return usage["prompt_tokens"], passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    windows = parser.add_mutually_exclusive_group()
    for window in (256, 512):
        windows.add_argument(f"--{window}k", dest="window", action="store_const", const=window,
                             help=f"Test close to {window * 1024} tokens")
    args = parser.parse_args()
    if args.window:
        # Calibrated for the pinned Qwen4 tokenizer. Reserve space for the follow-up.
        groups = 1628 if args.window == 256 else 3248
        big, ok = query(groups, 4687)
        if not args.window * 1000 <= big < args.window * 1024:
            raise SystemExit("Prompt length is outside the expected range.")
        follow_ok = query(groups, 4687, followup=True)[1]
        if not (ok and follow_ok):
            raise SystemExit(f"The {args.window}K retrieval or follow-up failed.")
        raise SystemExit(0)
    n, small_ok = query(48, 2718)
    medium_n, medium_ok = query(round(48 * 32000 / n), 9204)
    large_groups = round(48 * 126000 / (n - 110))
    big, ok = query(large_groups, 4687)
    if not (small_ok and medium_ok and ok and 120000 <= big <= 131072):
        raise SystemExit("Check the prompt length and retrieved codes.")
    if not query(large_groups, 4687, followup=True)[1]:
        raise SystemExit("The follow-up did not recover the file number.")
