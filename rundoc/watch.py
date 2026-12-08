"""rundoc watch: tail a job's log, ask the doctor about it, alert on faults, record everything.

  rundoc watch --file train.log --run sft2
  rundoc watch --cmd "modal app logs ap-XXXX" --run sft2 --backend openrouter
  some_job | rundoc watch --stdin --run sft2

Every check is appended to runs/<run>/checks.jsonl with the exact log window the doctor saw, so
once the run's real outcome is known (`rundoc outcome`), each window becomes a labelled example.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from . import backends
from .digest import last_step
from .inputs import build_prompt, build_window
from .metrics import RunState
from .prompt import parse

RUNS_DIR = Path(os.environ.get("RUNDOC_HOME", Path.home() / ".rundoc")) / "runs"


def _dur(s: float) -> str:
    return f"{s / 3600:.1f} h" if s >= 5400 else f"{s / 60:.0f} min" if s >= 90 else f"{s:.0f} s"


class Tail:
    """Collects lines from a file, command or stdin in a background thread."""

    def __init__(self, keep: int = 400):
        self.buf: collections.deque[str] = collections.deque(maxlen=keep)
        self.last_line_at = time.time()
        self.total = 0
        self.lock = threading.Lock()
        self.ended = False
        self.state = RunState()  # full metric history: the doctor's [history] line and the TUI's curves

    def push(self, line: str):
        with self.lock:
            self.buf.append(line.rstrip("\n"))
            self.total += 1
            self.last_line_at = time.time()
        self.state.feed(line)

    def follow_file(self, path: str):
        def run():
            while not os.path.exists(path):
                time.sleep(1)
            with open(path, errors="ignore") as f:
                for line in f.readlines()[-400:]:
                    self.push(line)
                while True:
                    line = f.readline()
                    if line:
                        self.push(line)
                    else:
                        time.sleep(0.5)
        threading.Thread(target=run, daemon=True).start()

    def follow_stream(self, stream):
        def run():
            for line in iter(stream.readline, ""):
                self.push(line)
            self.ended = True
        threading.Thread(target=run, daemon=True).start()

    def snapshot(self) -> tuple[list[str], float, int]:
        with self.lock:
            return list(self.buf), time.time() - self.last_line_at, self.total


def discord(webhook: str, msg: str):
    req = urllib.request.Request(webhook, json.dumps({"content": msg[:1900]}).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "rundoc"})
    urllib.request.urlopen(req, timeout=20)


class Doctor:
    """One check = digest the recent log, ask the backend, record the answer."""

    def __init__(self, run: str, backend: backends.Backend, discord_hook: str | None = None,
                 on_fault: str | None = None, quiet: bool = False, auto_stop: int = 0, goal: str | None = None):
        self.run, self.backend, self.hook, self.on_fault, self.quiet = run, backend, discord_hook, on_fault, quiet
        self.goal = goal  # what the run is for; shown to the doctor on every check
        self.stop_hook = None  # extra way to stop the job (e.g. a Modal Dict flag), called with the stop info
        self.auto_stop = auto_stop  # stop after this many stop-type verdicts in a row (0 = never)
        self.stop_streak, self.stopped = 0, False
        self.dir = RUNS_DIR / run
        self.dir.mkdir(parents=True, exist_ok=True)
        self.last_alert: str | None = None
        meta = self.dir / "run.json"
        if not meta.exists():
            meta.write_text(json.dumps({"run": run, "started": dt.datetime.now().isoformat(timespec="seconds"),
                                        "backend": backend.name, "model": backend.model}, indent=1))

    def say(self, msg: str):
        if not self.quiet:
            print(f"[rundoc] {msg}", flush=True)

    def check(self, lines: list[str], age: float, total: int, rows: list[dict] | None = None) -> dict | None:
        window = build_window(lines, self.run[:40], _dur(age), rows)
        if self.goal:
            head, _, body = window.partition("\n")
            window = f"{head}\n[goal] {self.goal}\n{body}"
        t0 = time.time()
        try:
            raw = self.backend.chat(build_prompt(window))
        except Exception as e:  # noqa: BLE001
            self.say(f"doctor call failed: {e}")
            return None
        verdict = parse(raw)
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        with open(self.dir / "checks.jsonl", "a") as f:
            f.write(json.dumps({"t": stamp, "step": last_step(lines), "lines": total, "age_s": round(age), "backend": self.backend.name,
                                "model": self.backend.model, "latency_s": round(time.time() - t0, 1),
                                "window": window, "verdict": verdict, "raw": raw}) + "\n")
        self._react(stamp, verdict, raw, total, last_step(lines))
        return verdict

    def request_stop(self, verdict: dict, step: int | None, why: str = "auto"):
        """Ask the run to save a checkpoint and stop. The trainer callback watches for the STOP file
        (all ranks, so DDP never hangs); for jobs without the callback, --on-fault runs as well.
        Logged as an intervention, so the stopped run is not later scored as a missed failure."""
        self.stopped = True
        info = {"t": dt.datetime.now().isoformat(timespec="seconds"), "step": step, "fault": verdict.get("fault"),
                "diagnosis": verdict.get("diagnosis", ""), "by": why}
        (self.dir / "STOP").write_text(json.dumps(info))
        with open(self.dir / "interventions.jsonl", "a") as f:
            f.write(json.dumps({"t": info["t"], "step": step, "what": f"rundoc {why}-stop: {info['fault']}", "auto": why == "auto"}) + "\n")
        msg = (f"⏹ **{self.run}**: {why}-stop after {self.stop_streak} straight `{info['fault']}` verdicts"
               f" (step {step}). Saving a checkpoint and stopping. {info['diagnosis']}")
        self.say(msg)
        if self.hook:
            try:
                discord(self.hook, msg)
            except Exception as e:  # noqa: BLE001
                self.say(f"discord failed: {e}")
        if self.stop_hook:
            try:
                self.stop_hook(info)
            except Exception as e:  # noqa: BLE001
                self.say(f"stop hook failed: {e}")
        if self.on_fault:  # jobs without the callback: e.g. 'modal app stop -y ap-XXXX' (no checkpoint save)
            self.say(f"running on-fault command: {self.on_fault}")
            subprocess.run(self.on_fault, shell=True)

    def _react(self, stamp, verdict, raw, total, step=None):
        if not verdict:
            self.say(f"{stamp} unparseable reply: {raw[:120]!r}")
            return
        is_stop = verdict["fault"] != "healthy" and str(verdict.get("action", "")).startswith("stop")
        self.stop_streak = self.stop_streak + 1 if is_stop else 0
        if self.auto_stop and self.stop_streak >= self.auto_stop and not self.stopped:
            self.request_stop(verdict, step)
        if verdict["fault"] == "healthy":
            self.say(f"{stamp} ok ({total} lines)")
            self.last_alert = None
            return
        if verdict["fault"] == self.last_alert:
            return
        self.last_alert = verdict["fault"]
        msg = (f"🚨 **{self.run}**: {verdict['fault']}\n{verdict.get('diagnosis', '')}\n"
               f"→ action: `{verdict.get('action', '')}`  (evidence lines {verdict.get('evidence', [])})")
        self.say(f"{stamp} {msg}")
        if self.hook:
            try:
                discord(self.hook, msg)
            except Exception as e:  # noqa: BLE001
                self.say(f"discord failed: {e}")
        if self.on_fault and is_stop and not self.auto_stop:
            self.say(f"running on-fault command: {self.on_fault}")
            subprocess.run(self.on_fault, shell=True)


def run_loop(doc: Doctor, tail: Tail, every: float = 60, stall_check: float = 600, once: bool = False):
    """Check when new lines have arrived (at most every `every` s), when the log goes quiet for
    `stall_check` s, and once more after the stream ends."""
    last_total, last_check = -1, 0.0
    while True:
        time.sleep(1 if once else 2)
        lines, age, total = tail.snapshot()
        if not lines:
            if tail.ended:
                break
            continue
        now = time.time()
        fresh = total != last_total and now - last_check >= every
        quiet = total == last_total and age >= stall_check and now - last_check >= stall_check
        if not (fresh or quiet or once or (tail.ended and total != last_total)):
            if tail.ended and total == last_total:
                break
            continue
        last_total, last_check = total, now
        doc.check(lines, age, total, tail.state.rows_copy())
        if once:
            break


def add_backend_args(ap: argparse.ArgumentParser):
    ap.add_argument("--backend", default=os.environ.get("RUNDOC_BACKEND", "local"), choices=list(backends.PRESETS))
    ap.add_argument("--model", default=os.environ.get("RUNDOC_MODEL"))
    ap.add_argument("--endpoint", default=None, help="override the backend's URL")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rundoc watch")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file")
    src.add_argument("--cmd")
    src.add_argument("--stdin", action="store_true")
    ap.add_argument("--run", "--name", dest="run", default="job")
    add_backend_args(ap)
    ap.add_argument("--every", type=float, default=60, help="seconds between checks when new lines arrive")
    ap.add_argument("--stall-check", type=float, default=600, help="also check after this many quiet seconds")
    ap.add_argument("--discord", default=os.environ.get("RUNDOC_DISCORD_WEBHOOK") or backends._env("RUNDOC_DISCORD_WEBHOOK"))
    ap.add_argument("--on-fault", default=None, help="shell command to run on a stop-type fault, e.g. 'modal app stop -y ap-XXXX'")
    ap.add_argument("--auto-stop", type=int, nargs="?", const=2, default=0, metavar="N",
                    help="after N stop-type verdicts in a row (default 2), write the run's STOP file so a trainer "
                         "using RundocCallback saves a checkpoint and stops; --on-fault then runs too")
    ap.add_argument("--once", action="store_true", help="check the current log once and exit")
    ap.add_argument("--goal", help="what the run is for; every check is judged against it")
    a = ap.parse_args(argv)

    doc = Doctor(a.run, backends.make(a.backend, a.model, a.endpoint), a.discord, a.on_fault, auto_stop=a.auto_stop,
                 goal=a.goal)
    tail = Tail()
    if a.file:
        tail.follow_file(a.file)
    elif a.cmd:
        p = subprocess.Popen(a.cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail.follow_stream(p.stdout)
    else:
        tail.follow_stream(sys.stdin)

    doc.say(f"watching {a.run} with {doc.backend.name}:{doc.backend.model} -> {doc.dir}")
    run_loop(doc, tail, a.every, a.stall_check, a.once)
    doc.say(f"done; tokens in={doc.backend.usage_in} out={doc.backend.usage_out}")


if __name__ == "__main__":
    main()
