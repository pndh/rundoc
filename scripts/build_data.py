"""Build Run Doctor train/test sets from the simulator.

Splits (independent random seeds, so no run is shared between them):
  train.jsonl     formats halo/hf/plain/json/tqdm + eval jobs
  test_A_in.jsonl same formats, new runs
  test_A_fmt.jsonl a log format never seen in training (kvlog), training jobs only
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rundoc.prompt import SYSTEM, answer, user_message  # noqa: E402
from rundoc.sim import HELDOUT_FORMATS, TRAIN_FAULTS, TRAIN_FORMATS, make_example  # noqa: E402

JOB_W = {"sft": 0.35, "rl": 0.35, "eval": 0.30}


def draw(rng: random.Random, formats: list[str], jobs: dict[str, float], healthy_p: float = 0.3):
    """Balanced over fault labels: pick the label first, then a job type that can show it."""
    faults = sorted({f for j in jobs for f in TRAIN_FAULTS[j]})
    fault = "healthy" if rng.random() < healthy_p else rng.choice(faults)
    ok = [j for j in jobs if fault == "healthy" or fault in TRAIN_FAULTS[j]]
    job = rng.choices(ok, weights=[jobs[j] for j in ok])[0]
    fmt = rng.choice(formats) if job != "eval" else "eval"
    return job, fault, fmt


def build(n: int, seed: int, formats: list[str], jobs: dict[str, float]) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    while len(rows) < n:
        job, fault, fmt = draw(rng, formats, jobs)
        ex = make_example(rng, fault, job, fmt)
        if not ex:
            continue
        rows.append({
            "messages": [
                {"role": "user", "content": SYSTEM + "\n\n" + user_message(ex["window"])},
                {"role": "assistant", "content": answer(ex["fault"], ex["evidence"], ex["diagnosis"])},
            ],
            "meta": {"fault": ex["fault"], "job": ex["job"], "fmt": ex["fmt"], "evidence": ex["evidence"]},
        })
    return rows


def window_hash(r: dict) -> str:
    w = r["messages"][0]["content"].split("Log window:\n", 1)[1].split("\n", 1)[1]
    return hashlib.sha1(w.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--test", type=int, default=400)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sets = {
        "train": build(a.train, 1, TRAIN_FORMATS, JOB_W),
        "test_A_in": build(a.test, 1001, TRAIN_FORMATS, JOB_W),
        "test_A_fmt": build(a.test // 2, 2002, HELDOUT_FORMATS, {"sft": 0.5, "rl": 0.5}),
    }
    train_h = {window_hash(r) for r in sets["train"]}
    for name, rows in sets.items():
        if name != "train":
            before = len(rows)
            rows[:] = [r for r in rows if window_hash(r) not in train_h]
            print(f"[dedup] {name}: removed {before - len(rows)} windows also in train")
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        c = collections.Counter(r["meta"]["fault"] for r in rows)
        print(f"[data] {name}: {len(rows)} rows", dict(sorted(c.items())))


if __name__ == "__main__":
    main()
