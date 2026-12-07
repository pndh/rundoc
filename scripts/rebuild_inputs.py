"""Regenerate the input side of existing examples with rundoc.inputs (keeps labels and answers).

Each example came from build_hf.example(run, H, cut). We find its run log again (HF trainer_state
or an injection run), find the cut by matching the old window exactly, and rebuild the user message
with the shared builder. Examples we cannot match are dropped and counted, never guessed.

  python scripts/rebuild_inputs.py data/eval/d1_test300.jsonl data/eval/d1_test300_v3.jsonl
"""
from __future__ import annotations

import argparse
import collections as C
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rundoc.digest import digest, render  # noqa: E402
from rundoc.inputs import build_window, fmt_entry  # noqa: E402

SEP = "Log window:\n"


def old_line(e: dict) -> str:  # build_hf.line before rundoc.inputs (key order as stored, no int step)
    return str({k: (float(f"{v:.4g}") if isinstance(v, float) and math.isfinite(v) else v)
                for k, v in e.items() if k != "total_flos"})


def old_window(run: str, H: list[dict], cut: int) -> str:
    lines = [old_line(e) for e in H[max(0, cut + 1 - 60): cut + 1]]
    return render(digest(lines), f"job: {run} | now: -- | last line: 10 s ago")


_cache: dict = {}


def histories(meta: dict) -> list[list[dict]]:
    rid = meta["run"]
    if rid in _cache:
        return _cache[rid]
    paths = []
    if meta.get("source", "").startswith("hf"):
        paths = [f"data/hf_raw/states/{rid.replace('/', '__', 1)}.json"]
    elif meta.get("source") == "inject":
        paths = sorted(glob.glob(f"data/inject/*/{rid.split('/', 1)[-1]}.json"))
    out = []
    for p in paths:
        try:
            d = json.load(open(p))
        except Exception:  # noqa: BLE001
            continue
        out.append([e for e in d.get("log_history") or [] if isinstance(e, dict) and "train_runtime" not in e])
    _cache[rid] = out
    return out


def rebuild(ex: dict) -> dict | None:
    content = ex["messages"][0]["content"]
    pre, sep, win = content.partition(SEP)
    if not sep:
        return None
    win_plain = "\n".join(ln for ln in win.split("\n") if not ln.startswith(("[trend] ", "[history] ")))
    run = win_plain.split("\n", 1)[0].removeprefix("job: ").split(" | ")[0]
    step = (ex["meta"].get("future") or {}).get("step")
    for H in histories(ex["meta"]):
        for cut in (i for i, e in enumerate(H) if e.get("step") == step):
            if old_window(run, H, cut) == win_plain:
                new = build_window([fmt_entry(e) for e in H[: cut + 1]], run)
                out = json.loads(json.dumps(ex))
                out["messages"][0]["content"] = pre + sep + new
                return out
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    a = ap.parse_args()
    n, bad = C.Counter(), C.Counter()
    with open(a.dst, "w") as f:
        for ln in open(a.src):
            ex = json.loads(ln)
            r = rebuild(ex)
            src = ex.get("meta", {}).get("source", "?")
            if r is None:
                bad[src] += 1
                continue
            n[src] += 1
            f.write(json.dumps(r) + "\n")
    print(f"{a.src} -> {a.dst}: rebuilt {dict(n)}, unmatched {dict(bad)}")


if __name__ == "__main__":
    main()
