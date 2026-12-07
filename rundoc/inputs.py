"""The doctor's input, built one way everywhere.

Training data (scripts/build_hf.py, label_inject.py), offline eval and live rundoc (watch, tui,
callback) all call build_window(), so the fine-tuned doctor sees in production exactly the format
it was trained on. tests/test_core.py checks that a run fed through the training path and through
the live path gives the same string.

  header      job: <run> | now: -- | last line: <age> ago
  [history]   the whole run so far: first / best / now for loss, eval_loss, grad_norm, reward
  [trend]     the arithmetic over the window (rundoc/trends.py)
  L1..Ln      the last WINDOW_ENTRIES metric entries (plus any other log lines among them),
              each entry normalised: keys sorted, numbers to 4 significant digits, step as int
"""
from __future__ import annotations

import math

from .digest import digest, render
from .metrics import TQDM, parse_line
from .prompt import SYSTEM, user_message
from .trends import add_trends

WINDOW_ENTRIES = 60
ENTRY_PREFIX = "{'"


def _num(v):
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def fmt_entry(e: dict) -> str:
    """One metrics entry as a log line. Same output for a trainer_state.json entry, a live
    on_log dict (floats or the strings newer transformers print) or a parsed stdout line."""
    rec = {}
    for k in sorted(e):
        if k == "total_flos" or k.startswith("_"):
            continue
        v = _num(e[k])
        if isinstance(v, float) and math.isfinite(v):
            v = int(v) if k in ("step", "global_step") and v.is_integer() else float(f"{v:.4g}")
        rec[k] = v
    return str(rec)


def normalise(lines: list[str]) -> list[str]:
    """Metric dict lines -> fmt_entry; progress bars dropped; anything else kept as is."""
    out = []
    for ln in lines:
        ln = ln.rstrip("\n")
        if "{" in ln and "}" in ln:
            rec = parse_line(ln)
            if rec:
                out.append(fmt_entry(rec))
                continue
        if TQDM.search(ln) and len(ln) < 200:
            continue
        out.append(ln)
    return out


def _g(x: float) -> str:
    return f"{x:.4g}"


HISTORY_KEYS = (("loss", "min"), ("eval_loss", "min"), ("grad_norm", "max"))


def history_line(rows: list[dict]) -> str | None:
    """The run so far, in one line: what the window alone cannot show (where loss started, its best)."""
    rows = [r for r in rows if r]
    if not rows:
        return None
    parts = []
    steps = [r["step"] for r in rows if isinstance(r.get("step"), (int, float)) and math.isfinite(r["step"])]
    if steps:
        parts.append(f"{int(max(steps))} steps logged")
    keys = list(HISTORY_KEYS)
    reward = next((k for r in rows for k in r if "reward" in k and "std" not in k), None)
    if reward:
        keys.append((reward, "peak"))
    for key, kind in keys:
        # values at the precision of the log lines, so live rows (full precision) and rows parsed
        # from training windows (4 significant digits) give the same line
        pts = [(r.get("step"), float(f"{r[key]:.4g}")) for r in rows if isinstance(r.get(key), (int, float))]
        fin = [(s, v) for s, v in pts if math.isfinite(v)]
        bad = len(pts) - len(fin)
        if len(fin) < 2:
            if bad:
                parts.append(f"{key} {bad} non-finite")
            continue
        first, now = fin[0][1], fin[-1][1]
        s, best = (min if kind == "min" else max)(fin, key=lambda p: p[1])
        word = {"min": "best", "max": "max", "peak": "peak"}[kind]
        at = f" at step {int(s)}" if isinstance(s, (int, float)) and math.isfinite(s) else ""
        p = f"{key} first {_g(first)}, {word} {_g(best)}{at}, now {_g(now)}"
        if kind == "min" and best > 0:
            p += f" ({now / best:.2f}x best)"
        if bad:
            p += f", {bad} non-finite"
        parts.append(p)
    return "[history] " + "; ".join(parts) if parts else None


def build_window(lines: list[str], run: str = "job", age: str = "10 s", rows: list[dict] | None = None) -> str:
    """lines: the log so far (or its tail). rows: every metric record of the run so far, when the
    caller keeps more history than `lines` (live RunState); otherwise parsed from `lines`."""
    norm = normalise(lines)
    idx = [i for i, ln in enumerate(norm) if ln.startswith(ENTRY_PREFIX)]
    start = idx[-WINDOW_ENTRIES] if len(idx) >= WINDOW_ENTRIES else 0
    window = render(digest(norm[start:]), f"job: {run} | now: -- | last line: {age} ago")
    window = add_trends(window)
    if rows is None:
        rows = [r for ln in norm if ln.startswith(ENTRY_PREFIX) and (r := parse_line(ln))]
    h = history_line(rows)
    if h:
        head, _, body = window.partition("\n")
        window = f"{head}\n{h}\n{body}"
    return window


def build_prompt(window: str) -> str:
    return SYSTEM + "\n\n" + user_message(window)
