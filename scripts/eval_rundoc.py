"""Score a watcher on Run Doctor test sets.

  python scripts/eval_rundoc.py --model <hf id or path> --sets A_in,A_fmt,C --seeds 3
  python scripts/eval_rundoc.py --watcher rules --sets A_in,A_fmt,C

Metrics per set (mean ± std over seeds for sampled models):
  detect_f1      fault-vs-healthy F1 (positive = fault)
  label_acc      exact fault label accuracy
  macro_f1       macro F1 over fault labels
  false_alarm    share of healthy windows flagged as faults
  evidence_hit   share of correctly detected faults whose cited lines overlap the true evidence
  valid_json     share of replies that parse
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rundoc.prompt import FAULTS, parse  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load(name: str) -> list[dict]:
    """A named test set (data/test_<name>.jsonl), or <path.jsonl>[:split1+split2] for the HF/inject sets."""
    if ".jsonl" in name:
        path, _, splits = name.partition(":")
        rows = [json.loads(l) for l in open(ROOT / path)]
        if splits:
            rows = [r for r in rows if r["meta"].get("split") in splits.split("+")]
        return rows
    return [json.loads(l) for l in open(ROOT / "data" / f"test_{name}.jsonl")]


def exists(name: str) -> bool:
    return (ROOT / name.partition(":")[0]).exists() if ".jsonl" in name else (ROOT / "data" / f"test_{name}.jsonl").exists()


def score(rows: list[dict], preds: list[dict | None]) -> dict:
    tp = fp = fn = 0
    label_ok = ev_hit = ev_n = healthy = alarms = 0
    per = collections.defaultdict(lambda: [0, 0, 0])  # tp, fp, fn per label
    for r, p in zip(rows, preds):
        gold = r["meta"]["fault"]
        pred = p["fault"] if p else "healthy"
        if pred in r["meta"].get("accept", []):
            pred = gold  # real incidents can fit more than one label
        g_f, p_f = gold != "healthy", pred != "healthy"
        tp += g_f and p_f; fp += (not g_f) and p_f; fn += g_f and not p_f
        if not g_f:
            healthy += 1; alarms += p_f
        label_ok += pred == gold
        if pred == gold:
            per[gold][0] += 1
        else:
            per[pred][1] += 1; per[gold][2] += 1
        if g_f and pred == gold:
            ev_n += 1
            cited = set(p.get("evidence") or []) if p else set()
            ev_hit += bool(cited & set(r["meta"].get("evidence") or []))
    # forecast: on windows with a known future, does the predicted next fault match (healthy counts)?
    from rundoc.prompt import forecast_of
    fut = [(r["meta"]["forecast_target"]["fault"], (forecast_of(p) or {}).get("fault", "healthy") if p else "healthy")
           for r, p in zip(rows, preds) if r["meta"].get("forecast_target")]
    fut_bad = [(g, q) for g, q in fut if g != "healthy"]
    f1 = lambda t, f_, n: 2 * t / (2 * t + f_ + n) if t else 0.0
    labels = [k for k in FAULTS if any(r["meta"]["fault"] == k for r in rows)]
    return {
        "n": len(rows),
        "detect_f1": f1(tp, fp, fn),
        "label_acc": label_ok / len(rows),
        "macro_f1": statistics.mean(f1(*per[k]) for k in labels),
        "false_alarm": alarms / max(healthy, 1),
        "evidence_hit": ev_hit / max(ev_n, 1),
        "valid_json": sum(p is not None for p in preds) / len(rows),
        "forecast_acc": (sum(g == q for g, q in fut) / len(fut)) if fut else float("nan"),
        "forecast_recall": (sum(g == q for g, q in fut_bad) / len(fut_bad)) if fut_bad else float("nan"),
        # of windows whose run stayed healthy, how many got a fault forecast (the forecast false-alarm rate)
        "forecast_false_alarm": (sum(q != "healthy" for g, q in fut if g == "healthy") / sum(g == "healthy" for g, _ in fut))
        if any(g == "healthy" for g, _ in fut) else float("nan"),
        # of fault forecasts made, how many were right (precision)
        "forecast_precision": (sum(g == q for g, q in fut if q != "healthy") / sum(q != "healthy" for _, q in fut))
        if any(q != "healthy" for _, q in fut) else float("nan"),
        "per_label_f1": {k: round(f1(*per[k]), 3) for k in labels},
    }


def run_rules(rows):
    from rundoc.rules import rules_watch
    return [rules_watch(r["messages"][0]["content"]) for r in rows]


def run_vllm(model: str, rows, seed: int, max_tokens: int, lora: str | None):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    global _LLM
    if "_LLM" not in globals():
        _LLM = LLM(model=model, max_model_len=6144, enable_lora=bool(lora), max_lora_rank=64,
                   gpu_memory_utilization=0.9, tokenizer_mode="mistral" if "inistral" in model else "auto")
    sp = SamplingParams(temperature=0.7 if seed else 0.0, top_p=0.95, max_tokens=max_tokens, seed=seed)
    msgs = [[{"role": "user", "content": r["messages"][0]["content"]}] for r in rows]
    req = LoRARequest("rd", 1, lora) if lora else None
    outs = _LLM.chat(msgs, sp, lora_request=req)
    texts = [o.outputs[0].text for o in outs]
    return texts


def run_api(backend: str, model: str | None, rows, seed: int, max_tokens: int):
    """Same backends the live watcher uses (rundoc/backends.py), so scores transfer to deployment."""
    import concurrent.futures as cf
    from rundoc import backends
    be = backends.make(backend, model)

    def one(r):
        try:
            return be.chat(r["messages"][0]["content"], max_tokens=max_tokens, temperature=0.7 if seed else 0.0, timeout=180)
        except Exception as e:  # noqa: BLE001
            return f"ERROR {e}"

    with cf.ThreadPoolExecutor(16) as ex:
        texts = list(ex.map(one, rows))
    print(f"[api] {be.name}:{be.model} tokens in={be.usage_in} out={be.usage_out}", flush=True)
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watcher", default="model", choices=["model", "rules", "api"])
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--backend", default="openrouter", help="for --watcher api: openrouter|mistral|nebius|hosted")
    ap.add_argument("--api-model", default=None, help="for --watcher api: model id (default: the backend's preset)")
    ap.add_argument("--sets", default="A_in,A_fmt,C")
    ap.add_argument("--seeds", type=int, default=1, help="seed 0 = greedy; seeds 1..n sampled")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--out", default="eval_out")
    ap.add_argument("--trends", action="store_true", help="add computed trend lines to each window (rundoc/trends.py)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seeds = [0] if a.watcher == "rules" or a.seeds == 1 else list(range(1, a.seeds + 1))
    summary = {}
    for name in a.sets.split(","):
        if not exists(name):
            print(f"[skip] no test_{name}.jsonl"); continue
        rows = load(name)[: a.limit or None]
        if a.trends:
            from rundoc.trends import add_trends
            for r in rows:
                c = r["messages"][0]["content"]
                pre, sep, win = c.partition("Log window:\n")
                r["messages"][0]["content"] = pre + sep + add_trends(win) if sep else c
        runs = []
        for seed in seeds:
            t0 = time.time()
            if a.watcher == "rules":
                preds = run_rules(rows); texts = [json.dumps(p) if p else "" for p in preds]
            else:
                texts = (run_vllm(a.model, rows, seed, a.max_tokens, a.lora) if a.watcher == "model"
                         else run_api(a.backend, a.api_model, rows, seed, a.max_tokens))
                preds = [parse(t) for t in texts]
            s = score(rows, preds); s["sec"] = round(time.time() - t0, 1)
            runs.append(s)
            tag = Path(name.partition(":")[0]).stem + ("_" + name.partition(":")[2] if ":" in name else "") if ".jsonl" in name else name
            with open(out / f"{tag}_seed{seed}.jsonl", "w") as f:
                for r, t, p in zip(rows, texts, preds):
                    f.write(json.dumps({"gold": r["meta"], "reply": t, "pred": p}) + "\n")
            print(f"[{name} seed {seed}] " + " ".join(f"{k} {v:.3f}" for k, v in s.items() if isinstance(v, float)), flush=True)
        import math
        agg = {}
        for k in runs[0]:
            vals = [r[k] for r in runs if isinstance(r.get(k), float) and not math.isnan(r[k])]
            if isinstance(runs[0][k], float) and vals:
                agg[k] = (statistics.mean(vals), statistics.pstdev(vals))
        summary[name] = {"mean_std": agg, "runs": runs}
        print(f"[{name}] " + " | ".join(f"{k} {m:.3f}±{s:.3f}" for k, (m, s) in agg.items()), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
