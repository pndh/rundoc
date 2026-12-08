"""Turn a training log into structured state: metric rows, progress, ETA.

Works on whatever the job prints: HF Trainer / TRL dicts (values may be strings in newer
transformers), 'key=value' lines, and tqdm bars. Keeps the full metric history (the doctor's
window only keeps the tail), which is what the TUI plots.
"""
from __future__ import annotations

import ast
import collections
import math
import re
import threading
import time

from .trends import KV

TQDM = re.compile(r"(\d+)/(\d+)\s*\[([\d:]+)<([\d:?]+)(?:,\s*([\d.]+)\s*(it/s|s/it))?")
METRICISH = re.compile(r"loss|grad_norm|reward|kl|entropy|acc|learning_rate|length|clip|pass|score|f1|exact|correct|success|win_rate", re.I)
NOT_SERIES = ("epoch", "step", "global_step", "total_flos", "train_runtime", "train_samples_per_second",
              "train_steps_per_second", "eval_runtime", "eval_samples_per_second", "eval_steps_per_second")


def _float(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


def parse_line(line: str) -> dict | None:
    """One metrics record from a log line, or None. Includes 'step' when the line has it."""
    if not METRICISH.search(line):
        return None
    a, b = line.find("{"), line.rfind("}")
    if 0 <= a < b:
        try:
            d = ast.literal_eval(line[a:b + 1])
            if isinstance(d, dict):
                rec = {str(k): f for k, v in d.items() if (f := _float(v)) is not None}
                if len(rec) >= 2 or (rec and "step" not in rec):
                    return rec
        except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
            pass
    pairs = KV.findall(line)
    if len(pairs) >= 2:
        rec = {}
        for k, v in pairs:
            f = _float(v)
            if f is None and v.lower() in ("nan", "inf", "-inf"):
                f = float(v)
            if f is not None:
                rec[k.lower()] = f
        if any(METRICISH.search(k) for k in rec):
            return rec
    return None


def _secs(hms: str) -> float | None:
    if "?" in hms:
        return None
    s = 0.0
    for p in hms.split(":"):
        s = s * 60 + float(p)
    return s


class RunState:
    """Everything the TUI shows that comes from the log itself. Thread-safe feed()."""

    def __init__(self, head_keep: int = 400, tail_keep: int = 300):
        self.rows: list[dict] = []           # metric records with 'step' filled in where known
        self.head: list[str] = []            # first lines: banner, model name, spec facts
        self.tail: collections.deque[str] = collections.deque(maxlen=tail_keep)
        self.progress: dict | None = None    # step, total, elapsed_s, eta_s, rate
        self.max_steps: int | None = None
        self.step: int | None = None
        self.lines = 0
        self.started = time.time()
        self.last_line_at = time.time()
        self.step_times: collections.deque[tuple[float, int]] = collections.deque(maxlen=50)
        self.finished = False
        self.version = 0                     # bumps on every change, for cheap redraw checks
        self._head_keep = head_keep
        self.lock = threading.Lock()

    def feed(self, line: str):
        line = line.rstrip("\n")
        with self.lock:
            self.lines += 1
            self.last_line_at = time.time()
            self.tail.append(line)
            if len(self.head) < self._head_keep:
                self.head.append(line)
            m = TQDM.search(line)
            if m:
                step, total = int(m.group(1)), int(m.group(2))
                rate = float(m.group(5)) if m.group(5) else None
                if rate and m.group(6) == "s/it":
                    rate = 1 / rate if rate else None
                self.progress = {"step": step, "total": total, "elapsed_s": _secs(m.group(3)),
                                 "eta_s": _secs(m.group(4)), "rate": rate}
                self.max_steps = self.max_steps or total
                self._at(step)
            ms = re.search(r"max_steps\s*[=:]\s*(\d+)", line) or re.search(r"Total optimization steps\s*=\s*([\d,]+)", line)
            if ms:
                self.max_steps = int(ms.group(1).replace(",", ""))
            if re.search(r"training finished|train_runtime", line):
                self.finished = True
            rec = parse_line(line)
            if rec:
                if "step" not in rec and "global_step" in rec:
                    rec["step"] = rec["global_step"]
                if "step" not in rec and self.step is not None:
                    rec["step"] = float(self.step)
                if "step" in rec:
                    self._at(int(rec["step"]))
                rec["_t"] = time.time()
                self.rows.append(rec)
            self.version += 1

    def _at(self, step: int):
        if self.step is None or step > self.step:
            self.step = step
            self.step_times.append((time.time(), step))

    # ------------------------------------------------------------ queries (call under no lock; copies)

    def rows_copy(self) -> list[dict]:
        with self.lock:
            return list(self.rows)

    def keys(self) -> list[str]:
        with self.lock:
            seen: dict[str, int] = {}
            for r in self.rows:
                for k in r:
                    if k not in NOT_SERIES and not k.startswith("_"):
                        seen[k] = seen.get(k, 0) + 1
        return [k for k, n in seen.items() if n >= 2]

    def series(self, key: str) -> tuple[list[float], list[float]]:
        with self.lock:
            pts = [(r.get("step", i), r[key]) for i, r in enumerate(self.rows) if key in r]
        return [p[0] for p in pts], [p[1] for p in pts]

    def rate(self) -> float | None:
        """Steps per second over recent progress (falls back to the tqdm rate)."""
        with self.lock:
            st = list(self.step_times)
            p = self.progress
        if len(st) >= 3 and st[-1][0] > st[0][0]:
            return (st[-1][1] - st[0][1]) / (st[-1][0] - st[0][0])
        return p["rate"] if p and p.get("rate") else None

    def eta_s(self) -> float | None:
        if self.progress and self.progress.get("eta_s") is not None and self.progress["step"] == self.step:
            return self.progress["eta_s"]
        r = self.rate()
        if r and self.max_steps and self.step is not None:
            return max(0.0, (self.max_steps - self.step) / r)
        return None

    def nonfinite(self) -> int:
        with self.lock:
            return sum(1 for r in self.rows for k, v in r.items() if not k.startswith("_") and isinstance(v, float) and not math.isfinite(v))
