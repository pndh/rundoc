"""Turn a raw training/eval log tail into a compact, numbered window the model reads.

The same code runs on simulated logs (training data) and on live logs (product), so the
model always sees one format. Every output line remembers which raw lines it came from,
so evidence line numbers can be mapped back.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
CURSOR_JUNK = re.compile(r"^(\s*\[A)+|^\s{20,}")
KV = re.compile(r"""['"]([\w/.\-]+)['"]\s*:\s*['"]?([-+\w.]+)['"]?""")
TEMPLATE = re.compile(r"[0-9a-f]{6,}|\d+(\.\d+)?(e[-+]?\d+)?")

# Keys shown first when a metrics dict is too long to keep whole.
PRIORITY = [
    "step", "epoch", "loss", "eval_loss", "grad_norm", "learning_rate", "lr",
    "reward", "reward_mean", "rewards/mean", "reward_std", "eval_accuracy", "eval_acc",
    "heldout_acc", "kl", "entropy", "completion_length", "completion_len",
    "train_runtime", "tokens_per_sec", "mem_gb",
]

MAX_LINE = 220


@dataclass
class Line:
    text: str
    src: list[int] = field(default_factory=list)


def _clean(raw: str) -> str:
    s = raw.rstrip("\n")
    if "\r" in s:
        s = s.split("\r")[-1]
    s = ANSI.sub("", s)
    s = CURSOR_JUNK.sub("", s)
    return s.rstrip()


def _compact_metrics(s: str) -> str:
    """Shrink long metric dicts to priority keys; leave other lines alone."""
    if len(s) <= MAX_LINE or "{" not in s:
        return s
    pairs = KV.findall(s)
    if len(pairs) < 4:
        return s
    d = dict(pairs)
    keys = [k for k in PRIORITY if k in d] + [k for k in d if k not in PRIORITY]
    out, n = [], 0
    for k in keys:
        piece = f"{k}: {d[k]}"
        if n + len(piece) > MAX_LINE - 12:
            break
        out.append(piece)
        n += len(piece) + 2
    prefix = s[: s.index("{")]
    return f"{prefix}{{{', '.join(out)}, …}}"


METRIC_KEY = re.compile(r"""['"]?\w*(loss|grad_norm|reward|acc|kl|entropy)\w*['"]?\s*[:=]\s*['"]?-?[\d.]""", re.I)


def _is_metrics(s: str) -> bool:
    return len(METRIC_KEY.findall(s)) >= 1 and len(KV.findall(s)) >= 2


def digest(raw_lines: list[str], max_lines: int = 120, max_chars: int = 7000) -> list[Line]:
    """Clean, compact and de-duplicate a log tail. Returns the last lines that fit."""
    lines: list[Line] = []
    for i, raw in enumerate(raw_lines):
        s = _clean(raw)
        if not s.strip():
            continue
        s = _compact_metrics(s)
        if len(s) > MAX_LINE:
            s = s[: MAX_LINE - 1] + "…"
        lines.append(Line(s, [i]))

    # Collapse runs of lines that differ only in numbers/hashes (progress bars, repeated warnings).
    merged: list[Line] = []
    count = 1
    # Metric lines are never collapsed: their numbers ARE the signal.
    for ln in lines:
        if merged and not _is_metrics(ln.text) and TEMPLATE.sub("#", merged[-1].text.split(" [×")[0]) == TEMPLATE.sub("#", ln.text):
            count += 1
            src = merged[-1].src + ln.src
            merged[-1] = Line(f"{ln.text} [×{count} similar]", src)
        else:
            count = 1
            merged.append(ln)

    merged = merged[-max_lines:]
    total, keep = 0, []
    for ln in reversed(merged):
        total += len(ln.text) + 8
        if total > max_chars:
            break
        keep.append(ln)
    return list(reversed(keep))


def render(lines: list[Line], header: str) -> str:
    body = "\n".join(f"L{i + 1}: {ln.text}" for i, ln in enumerate(lines))
    return f"{header}\n{body}"


def evidence_lines(lines: list[Line], flagged_src: set[int]) -> list[int]:
    """Window line numbers (1-based) whose raw sources include a flagged raw line."""
    return [i + 1 for i, ln in enumerate(lines) if flagged_src.intersection(ln.src)]


STEP_PATTERNS = [
    re.compile(r"""['"](?:global_)?step['"]\s*:\s*['"]?(\d+)"""),   # {'step': 40}
    re.compile(r"\b(\d+)/\d+\s*\["),                                # tqdm: 150/400 [01:02<02:00]
    re.compile(r"\bstep[\s=:]+(\d+)", re.I),                         # step 40 | step=40
]


def last_step(raw_lines: list[str]) -> int | None:
    """The latest training step mentioned in the log tail."""
    for raw in reversed(raw_lines[-400:]):
        for pat in STEP_PATTERNS:
            m = pat.findall(raw)
            if m:
                return int(m[-1])
    return None
