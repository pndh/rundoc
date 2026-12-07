"""The training pool the teacher labels: every train-split window from D2, D3 and the injected runs,
plus a sample of D1 (all non-healthy D1 windows, healthy ones up to --d1-healthy).

  python scripts/make_pool.py --out data/sft_pool.jsonl
"""
import argparse
import glob
import json
import random

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/sft_pool.jsonl")
ap.add_argument("--d1-healthy", type=int, default=900)
ap.add_argument("--inject", default="data/inject/pilot2_windows.jsonl,data/inject/pilot3_windows.jsonl")
a = ap.parse_args()
rng = random.Random(0)
pool = []
for f in ["data/hf/d2_events.jsonl", "data/hf/d3_sweeps.jsonl"]:
    pool += [r for r in map(json.loads, open(f)) if r["meta"]["split"] == "train"]
for f in a.inject.split(","):
    try:
        pool += [json.loads(l) for l in open(f)]
    except FileNotFoundError:
        print("missing", f)
d1 = [r for r in map(json.loads, open("data/hf/d1_forecast.jsonl")) if r["meta"]["split"] == "train"]
bad = [r for r in d1 if r["meta"]["fault"] != "healthy" or (r["meta"]["forecast_target"] or {}).get("fault", "healthy") != "healthy"]
ok = [r for r in d1 if r not in bad]
pool += bad + rng.sample(ok, min(a.d1_healthy, len(ok)))
rng.shuffle(pool)
with open(a.out, "w") as f:
    for r in pool:
        f.write(json.dumps(r) + "\n")
import collections as C
print(len(pool), C.Counter(r["meta"]["source"] for r in pool), C.Counter(r["meta"]["fault"] for r in pool))
