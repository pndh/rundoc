"""Early-warning labels, kept apart from the diagnosis labels in records.py.

The diagnosis export answers "what is wrong NOW", so a window one step before a crash is
correctly `healthy` there. Early warning needs a different target: "does the event happen
within the next H steps?" This module builds that target for one event:

  EVENT = the first non-finite (nan/inf) loss or grad_norm in the run.

For a snapshot taken at step s, with the event at step e (or none seen) and the log observed up
to step `last`:
  positive  s < e <= s + H                    the event happens within the horizon
  negative  no event in (s, s + H] and last >= s + H   we saw the whole horizon, nothing happened
  unknown   the log ends before s + H and no event was seen: NOT healthy, we can't tell
  after     e <= s                            the event already happened: not a forecasting example

  rundoc export-forecast OUT.jsonl [--horizon 100]      # recorded rundoc runs
  python scripts/forecast_replay.py ...                 # trainer_state traces + rules replay
"""
from __future__ import annotations

import ast
import json
import math
import re

POSITIVE, NEGATIVE, UNKNOWN, AFTER = "positive", "negative", "unknown", "after"
KEYS = ("loss", "grad_norm")
_DICT = re.compile(r"\{.*\}")


def _nonfinite(v) -> bool:
    try:
        return not math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def entry_from_line(line: str) -> dict | None:
    """A metrics dict from a log line ({'loss': ..., 'step': N}), or None. Window prefixes ("L12: ") are fine."""
    m = _DICT.search(line)
    if not m:
        return None
    s = m.group(0).replace("nan", "'nan'").replace("inf", "'inf'").replace("''", "'")
    try:
        d = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return d if isinstance(d, dict) and "step" in d else None


def first_event(entries: list[dict]) -> int | None:
    """Step of the first non-finite loss or grad_norm."""
    for e in entries:
        if any(k in e and _nonfinite(e[k]) for k in KEYS):
            return int(e["step"])
    return None


def label(s: int, event: int | None, last: int, horizon: int = 100) -> str:
    if event is not None and event <= s:
        return AFTER
    if event is not None and event <= s + horizon:
        return POSITIVE
    if event is not None or last >= s + horizon:  # an event past the horizon means we saw the horizon
        return NEGATIVE
    return UNKNOWN


def trace_from_windows(windows: list[str]) -> list[dict]:
    """Rebuild a run's metric trace from the log windows rundoc saw (deduplicated by step)."""
    by_step = {}
    for w in windows:
        for ln in w.splitlines():
            e = entry_from_line(ln)
            if e is not None:
                by_step.setdefault(int(e["step"]), e)
    return [by_step[k] for k in sorted(by_step)]


def export(argv):
    import argparse

    from .records import _checks, _interventions, _root
    ap = argparse.ArgumentParser(prog="rundoc export-forecast")
    ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=100)
    a = ap.parse_args(argv)
    counts = {POSITIVE: 0, NEGATIVE: 0, UNKNOWN: 0, AFTER: 0, "no_step": 0, "intervened": 0}
    with open(a.out, "w") as f:
        for d in sorted(_root().glob("*")):
            cs = _checks(d.name)
            if not cs:
                continue
            trace = trace_from_windows([c["window"] for c in cs])
            event = first_event(trace)
            oc = d / "outcome.json"
            o = json.loads(oc.read_text()) if oc.exists() else {}
            seen = [c["step"] for c in cs if c.get("step") is not None] + [e["step"] for e in trace]
            last = max(seen + [o.get("end_step") or 0]) if seen else 0
            iv = [x["step"] for x in _interventions(d.name) if x.get("step") is not None]
            for i, c in enumerate(cs):
                s = c.get("step")
                if s is None:
                    counts["no_step"] += 1
                    continue
                if iv and s >= min(iv) - a.horizon:  # an intervention inside the horizon changes the future
                    counts["intervened"] += 1
                    continue
                y = label(s, event, last, a.horizon)
                counts[y] += 1
                f.write(json.dumps({"window": c["window"], "label": y, "horizon": a.horizon, "event": "nonfinite_loss_or_grad",
                                    "run": d.name, "check": i, "step": s, "event_step": event, "last_step": last}) + "\n")
    print(f"[rundoc] forecast export -> {a.out}: {json.dumps(counts)}")
