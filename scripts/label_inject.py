"""Label the fault-injection runs by what the fault actually did, measured against clean twins.

A planted cause is not a label by itself: a fault that changed nothing is labelled healthy.
  python scripts/label_inject.py --dir data/inject/pilot1 --out data/inject/pilot1_labels.json
Also writes windows (same format as D1/D2) to data/inject/<sweep>_windows.jsonl.
"""
from __future__ import annotations

import argparse
import collections as C
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_hf import events, example  # noqa: E402


def finals(H):
    ev = [e["eval_loss"] for e in H if "eval_loss" in e and math.isfinite(e["eval_loss"])]
    tr = [e["loss"] for e in H if "loss" in e and math.isfinite(e["loss"])]
    return {"eval_end": ev[-1] if ev else None, "eval_best": min(ev) if ev else None,
            "loss_end": st.median(tr[-5:]) if tr else None, "nonfinite": any(
                ("loss" in e and not math.isfinite(e["loss"])) or ("eval_loss" in e and not math.isfinite(e["eval_loss"])) for e in H)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/inject/pilot1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = Path(a.dir)
    recs = [json.load(open(p)) for p in sorted(d.glob("*.json"))]
    clean = C.defaultdict(list)
    for r in recs:
        if r["cfg"]["fault"] == "clean":
            clean[r["cfg"]["base"]].append(finals(r["log_history"])["eval_end"])
    noise = {b: (st.mean(v), max(st.pstdev(v), 0.01 * st.mean(v))) for b, v in clean.items() if len(v) >= 2 and None not in v}
    rows = []
    wf = open(d.parent / f"{d.name}_windows.jsonl", "w")
    for r in recs:
        H = [e for e in r["log_history"] if "train_runtime" not in e]
        ev = events(H)
        f = finals(H)
        mu, sd = noise.get(r["cfg"]["base"], (None, None))
        delta = (f["eval_end"] - mu) if (mu is not None and f["eval_end"] is not None) else None
        z = delta / max(sd, 1e-3) if delta is not None else None
        real_effect = bool(f["nonfinite"] or ev or (z is not None and z > 3))
        label = (sorted(ev, key=ev.get)[0] if ev else ("divergence_nan" if f["nonfinite"] else
                 ("degraded" if real_effect else "healthy")))
        if r["error"] and "OutOfMemory" in r["error"]:
            label = "oom"
        rows.append({"name": r["cfg"]["name"], "cause": r["cfg"]["fault"], "base": r["cfg"]["base"], "steps": r["global_step"],
                     "error": r["error"], "events": ev, "eval_end": f["eval_end"], "eval_best": f["eval_best"],
                     "eval_delta_vs_clean": delta, "z": z, "real_effect": real_effect, "label": label})
        run = {"id": "inject/" + r["cfg"]["name"], "author": "inject", "sweep": f"inject/{r['cfg']['base']}",
               "family": r["cfg"]["base"], "kind": "sft_or_supervised", "created": "2026-12-06"}
        n = len(H)
        if n >= 10:
            ev_use = ev if ev else ({"divergence_nan": next((e.get("step", 0) for e in H if "loss" in e and not math.isfinite(e["loss"])), 0)}
                                    if label == "divergence_nan" else {})
            for frac in (0.3, 0.55, 0.8):
                ex = example(run, H, int(n * frac), ev_use, r["global_step"] >= 0.9 * (r["max_steps"] or 1), "inject")
                ex["meta"].update({"cause": r["cfg"]["fault"], "measured_label": label, "z_vs_clean": z, "split": "train"})
                if label == "degraded":  # worse than its twins but no named event: not "healthy", no clean target
                    ex["meta"]["forecast_target"] = None
                wf.write(json.dumps(ex) + "\n")
    wf.close()
    out = a.out or str(d.parent / f"{d.name}_labels.json")
    json.dump({"noise": noise, "runs": rows}, open(out, "w"), indent=1, default=str)
    print(f"clean eval_end mean/std per base: {noise}")
    print(f"{'run':34s} {'steps':>5s} {'eval_end':>9s} {'z':>7s}  label   events")
    for x in rows:
        ee = f"{x['eval_end']:.3f}" if x["eval_end"] is not None else "-"
        zz = f"{x['z']:.1f}" if x["z"] is not None else "-"
        print(f"{x['name']:34s} {x['steps']:5d} {ee:>9s} {zz:>7s}  {x['label']:15s} {x['events']}")


if __name__ == "__main__":
    main()
