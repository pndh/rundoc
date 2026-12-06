"""Baseline: the alert rules an engineer typically sets up on a training job.

nan/inf, OOM, kill/disconnect keywords, a stall timeout, a grad-norm threshold, eval loss
rising, truncation counters. No model. Used as the "regex + thresholds" baseline.
"""
from __future__ import annotations

import re
import statistics

NUM = r"['\"]?(-?[\d.]+(?:e[-+]?\d+)?|nan|inf)['\"]?"


def _series(text: str, key: str) -> list[tuple[int, float]]:
    out = []
    for i, line in enumerate(text.split("\n")):
        m = re.search(rf"\b{key}\b['\"]?\s*[:= ]\s*{NUM}", line)
        if m:
            try:
                out.append((i, float(m.group(1))))
            except ValueError:
                pass
    return out


def _lineno(text: str, i: int) -> int:
    m = re.match(r"L(\d+):", text.split("\n")[i])
    return int(m.group(1)) if m else 0


def _hit(text: str, pat: str) -> list[int]:
    return [_lineno(text, i) for i, l in enumerate(text.split("\n")) if re.search(pat, l)]


def rules_watch(content: str) -> dict:
    text = content.split("Log window:\n", 1)[-1]
    head = text.split("\n", 1)[0]

    def out(fault, ev):
        return {"status": "fault", "fault": fault, "evidence": ev[-8:], "diagnosis": "rule match", "action": ""}

    if ev := _hit(text, r"out of memory|OutOfMemory|No available memory for the cache"):
        return out("oom", ev)
    if ev := _hit(text, r"SIGTERM|disconnected|Broken pipe|CANCELLED|killed by|Runner terminated|^L\d+: Terminated"):
        return out("job_terminated", ev)
    if ev := _hit(text, r"Watchdog caught collective operation timeout"):
        return out("stalled", ev)
    m = re.search(r"last line: ([\d.]+) (s|min|h) ago", head)
    if m:
        sec = float(m.group(1)) * {"s": 1, "min": 60, "h": 3600}[m.group(2)]
        if sec > 15 * 60:
            return out("stalled", [len(text.split("\n")) - 1])
    for key in ("loss", "grad_norm"):
        bad = [i for i, v in _series(text, key) if v != v or v in (float("inf"), float("-inf"))]
        if bad:
            return out("divergence_nan", [_lineno(text, i) for i in bad])
    if ev := _hit(text, r"hit max_tokens"):
        return out("eval_truncation", ev)
    fr = [(i, int(a), int(b)) for i, l in enumerate(text.split("\n"))
          for a, b in re.findall(r"stop=(\d+) length=(\d+)", l)]
    if fr and sum(b for _, _, b in fr) / max(1, sum(a + b for _, a, b in fr)) > 0.1:
        return out("eval_truncation", [_lineno(text, i) for i, _, _ in fr])
    if ev := _hit(text, r"No space left|403 Forbidden|no checkpoint found"):
        return out("silent_save_failure", ev)
    gn = _series(text, "grad_norm")
    if len(gn) >= 6:
        med = statistics.median(v for _, v in gn[:-3])
        big = [i for i, v in gn if v > 10 * med]
        if big:
            fault = "grad_explosion" if gn[-1][1] > 5 * med else "loss_spike"
            return out(fault, [_lineno(text, i) for i in big])
    ev_loss = _series(text, "eval_loss")
    if len(ev_loss) >= 4 and all(b[1] > a[1] for a, b in zip(ev_loss[-4:], ev_loss[-3:])):
        return out("overfitting", [_lineno(text, i) for i, _ in ev_loss[-3:]])
    return {"status": "ok", "fault": "healthy", "evidence": [], "diagnosis": "no rule fired", "action": "none"}
