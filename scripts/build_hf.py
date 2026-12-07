"""Build D1 (forecast), D2 (events) and D3 (sweeps) from public HF trainer_state.json logs.

Each run's log_history is replayed as the lines rundoc's trainer callback would have seen, cut at a
few points, and every cut becomes one window. Labels come from what happened AFTER the cut in the
same run (the future), never from a model's opinion.

Strict event labels (the ones that survived the spot check):
  divergence_nan   loss or grad_norm non-finite, first seen after warmup (warmup = up to the LR peak)
  grad_explosion   rolling median of grad_norm stays above 8x its early median
  overfitting      eval_loss climbs 5%+ above its minimum (2+ evals after it) while train loss keeps falling
  loss_divergence  a stretch (15%+ of the run) of train loss 30%+ and 0.3+ above its earlier best

  python scripts/build_hf.py --raw data/hf_raw --out data/hf
Writes d1_forecast.jsonl, d2_events.jsonl, d3_sweeps.jsonl, splits.json and stats.json.
"""
from __future__ import annotations

import argparse
import collections as C
import hashlib
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rundoc.digest import digest, render  # noqa: E402
from rundoc.prompt import SYSTEM, user_message  # noqa: E402

PER_AUTHOR = 10
MIN_TRAIN_POINTS = 20
WINDOW_ENTRIES = 60


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def split_of(author: str) -> str:
    h = int(hashlib.sha1(author.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def warmup_end(H) -> int:
    lr = [(e.get("step", 0), fnum(e.get("learning_rate"))) for e in H if "learning_rate" in e]
    lr = [(s, v) for s, v in lr if v is not None and math.isfinite(v)]
    if not lr:
        return 0
    peak = max(v for _, v in lr)
    return next(s for s, v in lr if v >= 0.98 * peak)


def events(H) -> dict[str, int]:
    """label -> step where it became real."""
    out = {}
    w = warmup_end(H)
    # NaN counts only if it persists (3 of the next 5 logs) or the run ends. A log is bad if the loss is
    # non-finite, or the grad norm is non-finite while the loss reads exactly 0.0 (HF's dead-run signature),
    # or the eval loss is non-finite. A lone nan grad_norm on a skipped fp16 step is harmless and common.
    def bad(e):
        lo, gn, el = fnum(e.get("loss")), fnum(e.get("grad_norm")), fnum(e.get("eval_loss"))
        return ((lo is not None and not math.isfinite(lo)) or (el is not None and not math.isfinite(el))
                or (gn is not None and not math.isfinite(gn) and lo == 0.0))
    L = [(e.get("step", 0), fnum(e["loss"])) for e in H if "loss" in e]
    B = [(e.get("step", 0), bad(e)) for e in H if any(k in e for k in ("loss", "eval_loss"))]
    for i, (s_, b) in enumerate(B):
        if b:
            nxt = B[i + 1: i + 6]
            persists = len(nxt) < 2 or sum(x for _, x in nxt) >= min(3, len(nxt))
            if persists and s_ >= w:
                out["divergence_nan"] = s_
            if persists:
                break
    g = [(e.get("step", 0), fnum(e["grad_norm"])) for e in H if "grad_norm" in e]
    g = [(s, v) for s, v in g if v is not None and math.isfinite(v)]
    if len(g) >= 10:
        early = st.median(v for _, v in g[: len(g) // 2])
        if early >= 0.05:  # near-zero early grad norms (RL, DPO) make any ratio meaningless
            k = 5
            for i in range(k, len(g) + 1):
                if st.median(v for _, v in g[i - k:i]) > 8 * early and st.median(v for _, v in g[i - k:]) > 8 * early:
                    at = g[i - 1][0]
                    # and the loss has to show it: up 10%+ from its best, or non-finite, after the jump
                    before = [v for s_, v in L if s_ <= at and v is not None and math.isfinite(v)]
                    after = [v for s_, v in L if s_ > at and v is not None]
                    if before and after and (any(not math.isfinite(v) for v in after)
                                             or (min(before) > 0 and st.median(after[-5:]) > 1.10 * min(before))):
                        out["grad_explosion"] = at
                    break
    ev = [(e.get("step", 0), fnum(e["eval_loss"])) for e in H if "eval_loss" in e]
    ev = [(s, v) for s, v in ev if v is not None and math.isfinite(v)]
    trn = lambda a, b: [v for s_, v in L if a < s_ <= b and v is not None and math.isfinite(v)]
    if len(ev) >= 4:
        vals = [v for _, v in ev]
        i = vals.index(min(vals))
        if i < len(ev) - 2 and vals[-1] > min(vals) * 1.05:
            at = next(s for s, v in ev[i + 1:] if v > min(vals) * 1.05)
            # overfitting = eval up WHILE train loss keeps going down; eval and train both up is divergence
            t_before, t_after = trn(-1, ev[i][0]), trn(ev[i][0], H[-1].get("step", 0))
            if t_before and t_after and st.median(t_after[-5:]) < st.median(t_before[-5:]):
                out["overfitting"] = at
    # loss divergence: a stretch of at least 15% of the run whose median sits 30%+ (and 0.3+ nats) above the best
    # loss seen before it. Grad norm staying high through it makes it a grad_explosion instead.
    lv = [(s_, v) for s_, v in L if v is not None and math.isfinite(v)]
    if len(lv) > 400:
        lv = lv[:: len(lv) // 400 + 1]
    if len(lv) >= 20 and "divergence_nan" not in out and "grad_explosion" not in out:
        # compare against a SMOOTHED best (rolling median), and require the rise to beat the batch noise
        k = max(3, len(lv) // 40)
        vals = [v for _, v in lv]
        sm = [st.median(vals[max(0, i - k): i + k + 1]) for i in range(len(vals))]
        noise = st.median(abs(v - m) for v, m in zip(vals, sm)) * 1.4826 or 1e-9
        win = max(5, int(len(lv) * 0.15))
        pmin, m = [], float("inf")
        for v in sm:
            pmin.append(m)
            m = min(m, v)
        for i in range(k, len(lv) - win + 1):
            best = pmin[i]
            if best <= 0.1:
                continue
            med = st.median(vals[i:i + win])
            if med > 1.3 * best and med - best > max(0.3, 4 * noise):
                at = lv[i][0]
                gl = [v for s2, v in g if at <= s2 <= lv[i + win - 1][0]]
                early = st.median(v for _, v in g[: max(1, len(g) // 2)]) if g else 0
                out["grad_explosion" if (len(gl) >= 3 and early > 0 and st.median(gl) > 3 * early) else "loss_divergence"] = at
                break
    return out


def line(e: dict) -> str:
    rec = {k: (float(f"{v:.4g}") if isinstance(v, float) and math.isfinite(v) else v) for k, v in e.items()
           if k not in ("total_flos",)}
    return str(rec)


def window(run_name: str, H: list[dict], cut: int) -> str:
    """The log as the callback would show it, up to and including history entry index `cut`."""
    lines = [line(e) for e in H[max(0, cut + 1 - WINDOW_ENTRIES): cut + 1]]
    return render(digest(lines), f"job: {run_name} | now: -- | last line: 10 s ago")


def future(H, cut) -> dict:
    """Numbers the run reached after the cut: the forecast targets."""
    now_s = H[cut].get("step", 0)
    tr = [fnum(e["loss"]) for e in H[: cut + 1] if "loss" in e]
    tr_f = [fnum(e["loss"]) for e in H[cut + 1:] if "loss" in e]
    ev_now = [fnum(e["eval_loss"]) for e in H[: cut + 1] if "eval_loss" in e]
    ev_f = [fnum(e["eval_loss"]) for e in H[cut + 1:] if "eval_loss" in e]
    fin = lambda xs: [x for x in xs if x is not None and math.isfinite(x)]
    tr, tr_f, ev_now, ev_f = fin(tr), fin(tr_f), fin(ev_now), fin(ev_f)
    d = {"step": now_s, "steps_left": H[-1].get("step", 0) - now_s}
    if tr and tr_f:
        d["loss_now"] = st.median(tr[-5:])
        d["loss_end"] = st.median(tr_f[-5:])
    if ev_now and ev_f:
        d["eval_best_so_far"] = min(ev_now)
        d["eval_best_future"] = min(ev_f)
        d["eval_end"] = ev_f[-1]
        d["eval_improves"] = min(ev_f) < min(ev_now) * 0.99
    return d


def example(run, H, cut, ev_steps, complete, source):
    s = H[cut].get("step", 0)
    now = [k for k, at in ev_steps.items() if at <= s]
    ahead = sorted((at, k) for k, at in ev_steps.items() if at > s)
    fault_now = now[0] if now else "healthy"
    if ahead:
        target = {"fault": ahead[0][1], "horizon_steps": ahead[0][0] - s}
    elif complete and not now:
        target = {"fault": "healthy", "horizon_steps": H[-1].get("step", 0) - s}
    else:
        target = None  # already failed, or the run stopped early: future unknown
    w = window(run["sweep"].split("/")[-1][:40] or "run", H, cut)
    return {"messages": [{"role": "user", "content": SYSTEM + "\n\n" + user_message(w)}],
            "meta": {"fault": fault_now, "forecast_target": target, "future": future(H, cut), "run": run["id"],
                     "author": run["author"], "sweep": run["sweep"], "family": run["family"], "kind": run["kind"],
                     "created": run["created"], "split": split_of(run["author"]), "source": source}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/hf_raw")
    ap.add_argument("--out", default="data/hf")
    ap.add_argument("--cuts", type=int, default=3)
    ap.add_argument("--freeze", default="2026-12-07", help="runs created on/after this date are kept out (D6 is built from them later)")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    runs = json.load(open(raw / "runs.json"))
    runs = [r for r in runs if r["train_pts"] >= MIN_TRAIN_POINTS and r["created"] < a.freeze]
    cnt, kept = C.Counter(), []
    for r in sorted(runs, key=lambda r: r["id"]):
        if cnt[r["author"]] < PER_AUTHOR:
            cnt[r["author"]] += 1
            kept.append(r)
    sweep_size = C.Counter(r["sweep"] for r in kept)
    d1, d2, d3 = (open(out / f, "w") for f in ("d1_forecast.jsonl", "d2_events.jsonl", "d3_sweeps.jsonl"))
    stats = C.Counter()
    ev_runs = C.Counter()
    sweep_final = C.defaultdict(list)
    for r in kept:
        try:
            s = json.load(open(raw / "states" / (r["id"].replace("/", "__", 1) + ".json")))
        except Exception:  # noqa: BLE001
            continue
        H = [e for e in s.get("log_history") or [] if isinstance(e, dict) and "train_runtime" not in e]
        if len(H) < MIN_TRAIN_POINTS:
            continue
        ev = events(H)
        if "unlearn" in r["id"].lower() or "ascent" in r["id"].lower():
            ev.pop("loss_divergence", None)
        for k in ev:
            ev_runs[k] += 1
        gs, ms = s.get("global_step") or 0, s.get("max_steps") or 0
        complete = not ms or gs >= 0.9 * ms
        n = len(H)
        # D1: cuts spread over the run, never in the first 15% (nothing to forecast from yet)
        cuts = sorted({int(n * f) for f in (rng.uniform(0.15, 0.4), rng.uniform(0.4, 0.65), rng.uniform(0.65, 0.9))})[: a.cuts]
        for c in cuts:
            ex = example(r, H, c, ev, complete, "hf_forecast")
            d1.write(json.dumps(ex) + "\n")
            stats[f"d1_{ex['meta']['split']}"] += 1
        # D2: around each event: two cuts before it (forecast) and one after (detect)
        for k, at in ev.items():
            idx = [i for i, e in enumerate(H) if e.get("step", 0) <= at]
            j = idx[-1] if idx else 0
            for c in sorted({max(5, int(j * 0.6)), max(5, j - 3), min(n - 1, j + 2)}):
                ex = example(r, H, c, ev, complete, "hf_event")
                d2.write(json.dumps(ex) + "\n")
                stats[f"d2_{k}"] += 1
        # D3: runs in sweeps of 3+ (same setup, different settings): one mid-run cut, outcome kept for ranking
        if sweep_size[r["sweep"]] >= 3:
            c = int(n * 0.5)
            ex = example(r, H, c, ev, complete, "hf_sweep")
            fut = ex["meta"]["future"]
            sweep_final[r["sweep"]].append((fut.get("eval_end", fut.get("loss_end")), r["id"]))
            d3.write(json.dumps(ex) + "\n")
            stats["d3"] += 1
        stats["runs"] += 1
    for f in (d1, d2, d3):
        f.close()
    # rank within sweep (0 = best final eval/loss): "is this the run to kill?"
    rank = {}
    for sw, xs in sweep_final.items():
        xs = sorted((v, i) for v, i in xs if v is not None)
        for k, (_, i) in enumerate(xs):
            rank[i] = (k, len(xs))
    rows = [json.loads(l) for l in open(out / "d3_sweeps.jsonl")]
    with open(out / "d3_sweeps.jsonl", "w") as f:
        for ex in rows:
            if ex["meta"]["run"] in rank:
                ex["meta"]["sweep_rank"], ex["meta"]["sweep_n"] = rank[ex["meta"]["run"]]
            f.write(json.dumps(ex) + "\n")
    stats.update({f"runs_with_{k}": v for k, v in ev_runs.items()})
    json.dump({"per_author": PER_AUTHOR, "min_points": MIN_TRAIN_POINTS, "freeze": a.freeze, **stats},
              open(out / "stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
