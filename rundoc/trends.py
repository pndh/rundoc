"""Trend lines for the doctor: the arithmetic a model is bad at doing by eye over 100 log lines.

Reads metric values out of any log text (dict lines, 'key: v', 'key v'), builds a series per
interesting key, and states the facts: recent vs early level, distance from best, streaks.
No judgments: the doctor decides what they mean.
"""
from __future__ import annotations

import math
import re
import statistics as st

NUM = r"(-?(?:\d+\.?\d*(?:e[-+]?\d+)?|\.\d+)|nan|-?inf)"
KV = re.compile(r"""['"]?([A-Za-z_][\w/.\-]*)['"]?\s*[:=]\s*['"]?""" + NUM, re.I)
SPACED = re.compile(r"\b(loss|eval_loss|grad_norm|reward|kl|entropy|acc|accuracy)\s+" + NUM, re.I)
INTEREST = ("loss", "grad_norm", "reward", "acc", "kl", "entropy", "length", "len")
SKIP = ("learning_rate", "lr", "epoch", "step", "runtime", "per_second", "samples", "flos")


def _f(v: str) -> float:
    try:
        return float(v)
    except ValueError:
        return float("nan")


def series(lines: list[str]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for ln in lines:
        seen = set()
        for k, v in KV.findall(ln) + SPACED.findall(ln):
            k = k.lower()
            if k in seen or any(s == k or k.endswith("/" + s) or k.endswith("_" + s) for s in SKIP):
                continue
            if any(t in k for t in INTEREST):
                seen.add(k)
                out.setdefault(k, []).append(_f(v))
    return out


def _streak(xs: list[float]) -> int:
    n = 0
    for a, b in zip(reversed(xs[:-1]), reversed(xs[1:])):
        if b > a:
            n += 1
        else:
            break
    return n


def _g(x: float) -> str:
    return f"{x:.4g}"


def describe(k: str, xs: list[float]) -> str | None:
    bad = sum(not math.isfinite(x) for x in xs)
    f = [x for x in xs if math.isfinite(x)]
    if len(f) < 3:
        return f"{k}: {len(xs)} points, {bad} non-finite" if bad else None
    parts = [f"{k}: {len(xs)} points, last {_g(f[-1])}"]
    if bad:
        parts.append(f"{bad} non-finite")
    lower_better = "loss" in k
    best = min(f) if lower_better else max(f)
    if len(f) >= 6:
        early = st.median(f[: max(2, len(f) // 3)])
        recent = st.median(f[-max(2, len(f) // 5):])
        r = f" ({recent / early:.2f}x)" if early > 0 and recent > 0 else ""
        parts.append(f"early median {_g(early)}, recent median {_g(recent)}{r}")
    if best > 0 and min(f) >= 0:
        gap = (f[-1] - best) / abs(best) * 100
        if abs(gap) >= 1:
            parts.append(f"{'best' if lower_better or 'reward' in k or 'acc' in k else 'peak'} {_g(best)} at point {f.index(best) + 1}, now {gap:+.1f}% from it")
    s = _streak(f)
    if s >= 3:
        parts.append(f"rose {s} times in a row")
    return ", ".join(parts)


def first_last(lines: list[str]) -> list[str]:
    """Summary lines that report <key>_first and <key>_last: state the change."""
    out = []
    for ln in lines:
        d = {k.lower(): _f(v) for k, v in KV.findall(ln)}
        for k, a in d.items():
            if k.endswith("_first") and k[:-6] + "_last" in d:
                b = d[k[:-6] + "_last"]
                if math.isfinite(a) and math.isfinite(b) and a > 0:
                    out.append(f"[trend] {k[:-6]}: first {_g(a)} -> last {_g(b)} ({b / a:.1f}x within the stage)")
    return out[-4:]


def trend_lines(lines: list[str], max_keys: int = 6) -> list[str]:
    S = {k: v for k, v in series(lines).items() if not k.endswith(("_first", "_last", "_mean"))}
    order = sorted(S, key=lambda k: (0 if k in ("loss", "eval_loss", "grad_norm") else 1, -len(S[k])))
    out = []
    for k in order[:max_keys]:
        d = describe(k, S[k])
        if d:
            out.append("[trend] " + d)
    return out + first_last(lines)


def add_trends(window: str) -> str:
    """Insert trend lines after the window header (first line of a rendered window)."""
    if "\n[trend] " in window:  # already has them (built by rundoc.inputs)
        return window
    head, _, body = window.partition("\n")
    t = trend_lines(body.splitlines())
    return "\n".join([head] + t + [body]) if t else window
