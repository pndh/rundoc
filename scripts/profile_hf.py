"""Profile the downloaded HF training logs: what is usable, how runs group into sweeps, and what
the future-based labels look like. Output feeds the dataset spec.

  python scripts/profile_hf.py --raw data/hf_raw --out data/hf_raw/profile.json
"""
from __future__ import annotations

import argparse
import collections as C
import json
import math
import re
import statistics as st
from pathlib import Path


def num(x):
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return None


def finite(xs):
    return [v for v in xs if v is not None and math.isfinite(v)]


def family(base) -> str:
    b = (base[0] if isinstance(base, list) and base else base or "").lower()
    for k in ["qwen", "llama", "gemma", "mistral", "ministral", "phi", "deepseek", "smollm", "gpt2", "bert", "roberta", "t5",
              "whisper", "vit", "wav2vec", "olmo", "granite", "falcon", "nemotron", "gpt-oss", "distil", "deberta", "xlm", "bart"]:
        if k in b:
            return k
    return "other" if b else "unknown"


def stem(repo_id: str) -> str:
    """Sweep key: author + name with numbers and hyperparameter-ish tokens removed."""
    author, name = repo_id.split("/", 1)
    s = re.sub(r"(lr|bs|ep|epoch|seed|step|ckpt|checkpoint|r|alpha|wd|warmup)[-_]?[\d.e-]+", "", name.lower())
    s = re.sub(r"\d+(\.\d+)?", "", s)
    s = re.sub(r"[-_.]+", "-", s).strip("-")
    return f"{author}/{s}"


def kind(keys) -> str:
    if any(k.startswith(("reward", "rewards/", "completions/", "kl", "rl_")) for k in keys):
        return "rl"
    if any(k.startswith(("rewards/chosen", "logps/")) for k in keys):
        return "preference"
    return "sft_or_supervised"


def labels(H, s) -> dict:
    tr = finite(num(e.get("loss")) for e in H if "loss" in e)
    raw_bad = any(("loss" in e or "grad_norm" in e) and any(
        (v := num(e.get(k))) is not None and not math.isfinite(v) for k in ("loss", "grad_norm") if k in e) for e in H)
    gn = finite(num(e.get("grad_norm")) for e in H if "grad_norm" in e)
    ev = finite(num(e.get("eval_loss")) for e in H if "eval_loss" in e)
    out = {}
    out["nan"] = raw_bad
    if len(gn) >= 10:
        med = st.median(gn[: len(gn) // 2])
        late = st.median(gn[-max(3, len(gn) // 10):])
        out["grad_explosion"] = med > 0 and late > 8 * med
        out["spike"] = med > 0 and max(gn) > 20 * med and not out["grad_explosion"]
    if len(tr) >= 10:
        out["loss_rising"] = st.median(tr[-max(2, len(tr) // 5):]) > 1.5 * min(tr) and min(tr) > 0.05
    if len(ev) >= 4:
        i = ev.index(min(ev))
        out["overfit"] = i < len(ev) - 2 and ev[-1] > min(ev) * 1.10
    gs, ms = s.get("global_step") or 0, s.get("max_steps") or 0
    out["incomplete"] = bool(ms and gs < 0.9 * ms)
    return {k: bool(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/hf_raw")
    ap.add_argument("--out", default="data/hf_raw/profile.json")
    ap.add_argument("--min-points", type=int, default=20)
    a = ap.parse_args()
    raw = Path(a.raw)
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(raw / "index.jsonl")}
    runs = []
    for p in (raw / "states").glob("*.json"):
        rid = p.stem.replace("__", "/", 1)
        try:
            s = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(s, dict):
            continue
        H = s.get("log_history") or []
        keys = {k for e in H for k in e}
        m = meta.get(rid, {})
        tr_pts = sum("loss" in e for e in H)
        runs.append({"id": rid, "author": rid.split("/")[0], "sweep": stem(rid), "family": family(m.get("base_model")),
                     "kind": kind(keys), "n": len(H), "train_pts": tr_pts, "eval_pts": sum("eval_loss" in e for e in H),
                     "grad": "grad_norm" in keys, "max_steps": s.get("max_steps"), "created": m.get("created", "")[:10],
                     "from_ckpt": "checkpoint-" in m.get("file", ""), "labels": labels(H, s)})
    usable = [r for r in runs if r["train_pts"] >= a.min_points]
    by_author = C.Counter(r["author"] for r in usable)
    by_sweep = C.Counter(r["sweep"] for r in usable)
    capped, cnt = [], C.Counter()
    for r in sorted(usable, key=lambda r: r["id"]):
        if cnt[r["author"]] < 10:
            cnt[r["author"]] += 1
            capped.append(r)
    lab = lambda rs: {k: sum(r["labels"].get(k, False) for r in rs) for k in ["nan", "grad_explosion", "spike", "loss_rising", "overfit", "incomplete"]}
    prof = {
        "downloaded": len(runs), "usable_ge_min_points": len(usable), "authors": len(by_author), "sweeps": len(by_sweep),
        "sweeps_ge_3_runs": sum(1 for v in by_sweep.values() if v >= 3), "runs_in_sweeps_ge_3": sum(v for v in by_sweep.values() if v >= 3),
        "top_authors": by_author.most_common(8),
        "capped_10_per_author": len(capped),
        "with_eval_curve_ge4": sum(r["eval_pts"] >= 4 for r in capped), "with_grad_norm": sum(r["grad"] for r in capped),
        "kind": C.Counter(r["kind"] for r in capped), "family": C.Counter(r["family"] for r in capped).most_common(15),
        "labels_capped": lab(capped), "clean_capped": sum(not any(r["labels"].values()) for r in capped),
        "median_points": st.median(r["train_pts"] for r in capped) if capped else 0,
        "created_by_month": sorted(C.Counter(r["created"][:7] for r in capped).items())[-8:],
    }
    Path(a.out).write_text(json.dumps(prof, indent=1, default=str))
    json.dump(runs, open(raw / "runs.json", "w"))
    print(json.dumps(prof, indent=1, default=str))


if __name__ == "__main__":
    main()
