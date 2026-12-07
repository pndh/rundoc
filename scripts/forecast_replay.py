"""Label early-warning snapshots on real traces and replay the rules baseline on them. No API, no GPU.

Event: the first non-finite loss or grad_norm. Each snapshot at step s is positive (event within
the next H steps), negative (the full horizon was seen, no event), unknown (log ended first) or
after (event already happened). The rules see the same window a live doctor would.

  python scripts/forecast_replay.py --horizon 100
"""
from __future__ import annotations

import argparse
import collections as C
import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rundoc.digest import digest, render  # noqa: E402
from rundoc.forecast import AFTER, NEGATIVE, POSITIVE, UNKNOWN, first_event, label  # noqa: E402
from rundoc.rules import rules_watch  # noqa: E402

WINDOW = 60


def load_history(path: str) -> list[dict]:
    d = json.load(open(path))
    H = d.get("log_history") or []
    return [e for e in H if isinstance(e, dict) and "step" in e and "train_runtime" not in e]


def snapshots(H, max_snaps):
    idx = list(range(5, len(H)))
    if len(idx) > max_snaps:
        stride = len(idx) / max_snaps
        idx = [idx[int(i * stride)] for i in range(max_snaps)]
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--hf-negatives", type=int, default=150, help="HF runs without any non-finite value, as controls")
    ap.add_argument("--max-snaps", type=int, default=40)
    ap.add_argument("--out", default="data/forecast_replay.json")
    a = ap.parse_args()
    rng = random.Random(0)
    runs = json.load(open("data/hf_raw/runs.json"))
    hf_pos = [r["id"] for r in runs if r["labels"].get("nan") and r["train_pts"] >= 20]
    hf_neg = rng.sample([r["id"] for r in runs if not r["labels"].get("nan") and r["train_pts"] >= 20], a.hf_negatives)
    traces = [("inject", p) for p in sorted(glob.glob("data/inject/pilot2/*.json"))]
    traces += [("hf", f"data/hf_raw/states/{i.replace('/', '__', 1)}.json") for i in hf_pos + hf_neg]

    counts = C.Counter()
    conf = C.Counter()          # (source, label, rules_warned)
    lead = []                   # steps between the first rules warning and the event, per positive run
    per_run = []
    for src, path in traces:
        try:
            H = load_history(path)
        except Exception:  # noqa: BLE001
            continue
        if len(H) < 10:
            continue
        ev = first_event(H)
        last = H[-1]["step"]
        first_warn = None
        run_labels = C.Counter()
        for i in snapshots(H, a.max_snaps):
            s = H[i]["step"]
            y = label(s, ev, last, a.horizon)
            win = render(digest([str(e) for e in H[max(0, i + 1 - WINDOW): i + 1]]), "job: run | now: -- | last line: 10 s ago")
            warned = rules_watch("Log window:\n" + win)["fault"] != "healthy"
            counts[(src, y)] += 1
            run_labels[y] += 1
            conf[(src, y, warned)] += 1
            if warned and y == POSITIVE and first_warn is None:
                first_warn = s
        if ev is not None and first_warn is not None:
            lead.append(ev - first_warn)
        per_run.append({"src": src, "path": path, "event_step": ev, "last_step": last, "labels": dict(run_labels)})

    def rate(src, y):
        n = conf[(src, y, True)] + conf[(src, y, False)]
        return (conf[(src, y, True)] / n if n else None), n

    report = {"horizon": a.horizon, "runs": len(per_run),
              "runs_with_event": sum(r["event_step"] is not None for r in per_run),
              "snapshots": {f"{s}/{y}": n for (s, y), n in sorted(counts.items())}}
    for src in ("inject", "hf"):
        report[f"rules_{src}"] = {
            "warn_rate_on_positive (recall)": rate(src, POSITIVE),
            "warn_rate_on_negative (false alarm)": rate(src, NEGATIVE),
            "warn_rate_on_unknown": rate(src, UNKNOWN),
            "warn_rate_after_event (detection)": rate(src, AFTER),
        }
    report["rules_lead_steps_when_warned_early"] = sorted(lead)
    Path(a.out).write_text(json.dumps({"report": report, "runs": per_run}, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
