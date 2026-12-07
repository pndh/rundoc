"""Replay a recorded training run as a live log, for demos (no GPU needed).

Prints a run's log_history the way the HF Trainer callback logs it, one entry at a time, with a
tqdm-style progress line, at a chosen speed. Pipe it into rundoc:

  python scripts/demo_replay.py data/inject/pilot3/smol135-lr_x30-s2.json --rate 4 \
    | python -m rundoc watch --stdin --run demo-lr30 --backend meta --every 8

Good runs to show (from the injection pilots):
  (examples/replays/lr_x30.json and healthy.json ship with the repo)
  smol135-lr_x30-s2.json        loss jumps early and stays up      -> loss_divergence
  smol135-fp16_x100-s2.json     loss pinned at 0.0, grad_norm nan  -> divergence_nan
  qwen05-overfit_tiny32-s1.json eval loss turns up, train keeps falling -> overfitting
  smol135-clean-s1.json         a healthy control: the doctor should stay quiet

--rate is log entries per second. Any trainer_state.json from the Hub works too (--hf).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time


def fmt(e: dict) -> str:
    rec = {k: (float(f"{v:.4g}") if isinstance(v, float) and math.isfinite(v) else v) for k, v in e.items()
           if k != "total_flos"}
    return str(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="injection run json (has log_history) or a trainer_state.json")
    ap.add_argument("--rate", type=float, default=4.0, help="log entries per second")
    ap.add_argument("--start", type=int, default=0, help="skip this many entries first")
    ap.add_argument("--no-progress", action="store_true")
    a = ap.parse_args()
    d = json.load(open(a.path))
    H = [e for e in d["log_history"] if "train_runtime" not in e]
    total = d.get("max_steps") or (H[-1].get("step") if H else 0)
    name = (d.get("cfg") or {}).get("name", a.path.rsplit("/", 1)[-1])
    out = sys.stdout
    base = d.get("base_model") or ""
    # batch facts of the injection pilots (infra/modal_inject.py BASES), for runs that don't record them
    known = {"smol135": (16, 1), "smol360": (8, 2), "qwen05": (4, 4)}.get((d.get("cfg") or {}).get("base"), (None, None))
    d.setdefault("per_device_batch", known[0])
    d.setdefault("grad_accum", known[1])
    if base:
        out.write(f"Loading checkpoint shards for model_name_or_path={base}\n")
    out.write("***** Running training *****\n")
    for k, v in (("Num examples", d.get("num_examples")), ("Num Epochs", d.get("num_epochs") or 1),
                 ("Instantaneous batch size per device", d.get("per_device_batch")),
                 ("Gradient Accumulation steps", d.get("grad_accum")), ("Total optimization steps", total)):
        if v:
            out.write(f"  {k} = {v:,}\n")
    out.write(f"  run={name}\n")
    for e in H[a.start:]:
        out.write(fmt(e) + "\n")
        if not a.no_progress and "step" in e and "loss" in e:
            s = e["step"]
            pct = int(100 * s / max(total, 1))
            out.write(f"{pct:3d}%|{'█' * (pct // 10):10s}| {s}/{total}\n")
        out.flush()
        time.sleep(1 / a.rate)
    out.write(f"training finished at step {H[-1].get('step') if H else 0}\n")
    out.flush()


if __name__ == "__main__":
    main()
