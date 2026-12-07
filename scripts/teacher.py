"""Teacher pass (STaR-style): Muse writes the doctor's replies for training windows.

1. blind: Muse sees only the window (+ trend lines) and answers. Kept when its fault-now AND its
   forecast fault match what really happened. This also measures Muse as a baseline.
2. hint: for windows it got wrong, Muse is told what happened next and writes the reply the
   doctor should have given, citing only what the window shows. Marked rationalized=True.

The labels in the kept replies are always overwritten with the real outcome; Muse only supplies
wording, evidence lines and the probability.

  python scripts/teacher.py --in data/hf/d2_events.jsonl --split val,test --mode blind --out data/teacher/d2_valtest_blind.jsonl
  python scripts/teacher.py --in data/sft_pool.jsonl --mode star --out data/teacher/sft.jsonl
"""
from __future__ import annotations

import argparse
import collections as C
import concurrent.futures as cf
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rundoc import backends  # noqa: E402
from rundoc.prompt import ACTIONS, forecast_of, parse  # noqa: E402
from rundoc.trends import add_trends  # noqa: E402


def with_trends(content: str) -> str:
    pre, sep, win = content.partition("Log window:\n")
    return pre + sep + add_trends(win) if sep else content


def truth(meta: dict) -> tuple[str, str | None]:
    t = meta.get("forecast_target")
    return meta["fault"], (t or {}).get("fault")


def hindsight(meta: dict) -> str:
    now, fut = truth(meta)
    t = meta.get("forecast_target") or {}
    f = meta.get("future") or {}
    parts = [f"Fault present at the end of this window: {now}."]
    if fut and fut != "healthy":
        parts.append(f"What happened next: {fut} became real {t.get('horizon_steps')} steps later.")
    elif fut == "healthy":
        parts.append(f"What happened next: the run finished {t.get('horizon_steps')} steps later with no fault.")
    if "eval_best_future" in f:
        parts.append(f"Eval loss: best so far {f['eval_best_so_far']:.4g}, best after this point {f['eval_best_future']:.4g}, final {f['eval_end']:.4g}.")
    if "loss_end" in f:
        parts.append(f"Train loss: now ~{f['loss_now']:.4g}, at the end ~{f['loss_end']:.4g}.")
    return " ".join(parts)


HINT = ("\n\nHindsight for you, the teacher (the doctor never sees this): {h}\n"
        "Write the JSON reply a careful doctor should have given from the log window ALONE. "
        "Use the true labels above for fault and forecast.fault. Cite only line numbers that show the evidence, "
        "and put the key numbers from the window in the diagnosis. Do not mention hindsight or the future outcome as known; "
        "state the forecast as a forecast. Reply with the JSON object only.")


def fix_labels(v: dict, meta: dict) -> dict:
    now, fut = truth(meta)
    v = dict(v)
    v["fault"], v["status"], v["action"] = now, ("ok" if now == "healthy" else "fault"), ACTIONS[now]
    t = meta.get("forecast_target")
    if t:
        fc = forecast_of(v) or {"probability": 0.8}
        v["forecast"] = {"fault": t["fault"], "probability": fc["probability"], "horizon_steps": t.get("horizon_steps") or 0}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--split", default="", help="comma list of meta.split values to keep")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["blind", "star"], default="blind")
    ap.add_argument("--backend", default="meta")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    if a.split:
        rows = [r for r in rows if r["meta"].get("split") in a.split.split(",")]
    rows = rows[: a.limit or None]
    be = backends.make(a.backend, a.model)

    def blind(r):
        try:
            raw = be.chat(with_trends(r["messages"][0]["content"]), max_tokens=600, timeout=180)
        except Exception as e:  # noqa: BLE001
            raw = f"ERROR {e}"
        return raw

    with cf.ThreadPoolExecutor(a.workers) as ex:
        raws = list(ex.map(blind, rows))
    score = C.Counter()
    keep, miss = [], []
    for r, raw in zip(rows, raws):
        v = parse(raw)
        now, fut = truth(r["meta"])
        pf = (forecast_of(v) or {}).get("fault") if v else None
        ok_now = bool(v) and v["fault"] == now
        ok_fut = fut is None or (pf or "healthy") == fut
        score["n"] += 1
        score["valid"] += bool(v)
        score["now_ok"] += ok_now
        score[f"now_{now}"] += 1
        score[f"now_{now}_ok"] += ok_now
        if fut:
            score["fut_n"] += 1
            score["fut_ok"] += ok_fut
            score[f"fut_{fut}"] += 1
            score[f"fut_{fut}_ok"] += ok_fut
        if not ok_now and now == "healthy" and v and v["fault"] != "healthy":
            score["false_alarm"] += 1
        (keep if (ok_now and ok_fut) else miss).append((r, v, raw))
    hinted = []
    if a.mode == "star" and miss:
        def hint(item):
            r, _, _ = item
            try:
                return be.chat(with_trends(r["messages"][0]["content"]) + HINT.format(h=hindsight(r["meta"])), max_tokens=600, timeout=180)
            except Exception as e:  # noqa: BLE001
                return f"ERROR {e}"
        with cf.ThreadPoolExecutor(a.workers) as ex:
            hinted = list(ex.map(hint, miss))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r, v, raw in keep:
            f.write(json.dumps({"messages": [{"role": "user", "content": with_trends(r["messages"][0]["content"])},
                                             {"role": "assistant", "content": json.dumps(fix_labels(v, r["meta"]))}],
                                "meta": {**r["meta"], "teacher": f"{be.name}:{be.model}", "rationalized": False}}) + "\n")
        for (r, _, _), raw in zip(miss, hinted):
            v = parse(raw)
            if not v:
                score["hint_unusable"] += 1
                continue
            score["hint_kept"] += 1
            f.write(json.dumps({"messages": [{"role": "user", "content": with_trends(r["messages"][0]["content"])},
                                             {"role": "assistant", "content": json.dumps(fix_labels(v, r["meta"]))}],
                                "meta": {**r["meta"], "teacher": f"{be.name}:{be.model}", "rationalized": True}}) + "\n")
        if a.mode == "blind":
            for r, v, raw in miss:  # keep blind misses too, for inspection
                f.write(json.dumps({"miss": True, "meta": r["meta"], "reply": raw[:2000]}) + "\n")
    score["tokens_in"], score["tokens_out"] = be.usage_in, be.usage_out
    print(json.dumps(score, indent=1, sort_keys=True))
    Path(a.out + ".score.json").write_text(json.dumps(score, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
