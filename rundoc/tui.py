"""rundoc tui: one screen for a training run. Specs, live curves, progress, GPU, and the doctor.

  python train.py 2>&1 | rundoc tui --stdin --run sft2 --backend meta
  rundoc tui --file train.log --run sft2 --backend local
  rundoc tui --cmd "modal app logs ap-XXXX" --run sft2 --no-doctor
  rundoc tui --run sft2            # attach to a run whose trainer uses RundocCallback

Keys: q quit · c ask the doctor now · s stop the run (press twice; the trainer saves a checkpoint) ·
l show/hide the log · p pause the doctor.

Needs the optional extra:  pip install 'rundoc[tui]'
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import os
import subprocess
import sys
import time
from pathlib import Path

from . import backends, specs
from .metrics import RunState
from .watch import RUNS_DIR, Doctor, Tail, add_backend_args

try:
    from rich.text import Text
    from textual import work
    from textual.app import App, ComposeResult
    from textual.containers import Horizontal, Vertical
    from textual.widgets import Footer, RichLog, Static
    from textual_plotext import PlotextPlot
except ImportError:  # pragma: no cover
    sys.exit("rundoc tui needs the optional extra:  pip install 'rundoc[tui]'   (textual, textual-plotext)")


# ------------------------------------------------------------------ helpers

TASK_SCORE = re.compile(r"^(eval|test|val)[_/].*(acc|pass|score|f1|exact|correct|success|win)", re.I)

GROUPS = [  # (title, predicate, max series). First 4 groups with data become the charts.
    # the held-out task score first: it is the curve that says whether the model is getting better
    ("task score (held out)", lambda k: bool(TASK_SCORE.search(k)) and "loss" not in k and "runtime" not in k, 2),
    ("loss", lambda k: "loss" in k, 4),
    ("reward", lambda k: "reward" in k and "std" not in k, 3),
    ("kl / entropy", lambda k: k.split("/")[-1] in ("kl", "entropy") or k.endswith(("_kl", "_entropy")), 3),
    ("grad norm", lambda k: "grad_norm" in k, 2),
    ("completion length", lambda k: "length" in k and "std" not in k, 2),
    ("eval", lambda k: k.startswith("eval_") and "loss" not in k, 3),
    ("learning rate", lambda k: k in ("learning_rate", "lr"), 1),
]
COLORS = ["cyan", "magenta", "green", "yellow"]
FAULT_STYLE = {"healthy": "green"}


def dur(s: float | None) -> str:
    if s is None or not math.isfinite(s):
        return "–"
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def g(x) -> str:
    return f"{x:.4g}" if isinstance(x, float) else str(x)


class StateTail(Tail):
    """The watcher's Tail (what the doctor reads), sharing the structured RunState the TUI plots."""

    def __init__(self, state: RunState):
        super().__init__()
        self.state = state


class Checks:
    """Reads the run's checks.jsonl incrementally: works for our own doctor and for a callback's."""

    def __init__(self, path: Path):
        self.path, self.pos, self.items = path, 0, []

    def poll(self) -> bool:
        if not self.path.exists():
            return False
        with open(self.path) as f:
            f.seek(self.pos)
            new = f.readlines()
            self.pos = f.tell()
        for ln in new:
            try:
                c = json.loads(ln)
            except json.JSONDecodeError:
                continue
            self.items.append({k: c.get(k) for k in ("t", "step", "verdict", "latency_s", "model", "backend")})
        return bool(new)


# ------------------------------------------------------------------ widgets


class Chart(PlotextPlot):
    def draw(self, title: str, series: list[tuple[str, list[float], list[float]]], marks: list[tuple[int, str]]):
        p = self.plt
        p.clear_figure()
        p.title(title)
        ys_all = []
        for i, (k, xs, ys) in enumerate(series):
            pts = [(x, y) for x, y in zip(xs, ys) if math.isfinite(y)]
            if not pts:
                continue
            ys_all += [y for _, y in pts]
            p.plot([a for a, _ in pts], [b for _, b in pts], label=k, color=COLORS[i % len(COLORS)], marker="braille")
            bad = [x for x, y in zip(xs, ys) if not math.isfinite(y)]
            if bad:
                p.scatter(bad, [pts[-1][1]] * len(bad), marker="x", color="red", label=f"{k} nan/inf")
        if ys_all and title != "learning rate" and min(ys_all) > 0 and max(ys_all) / min(ys_all) > 50:
            p.yscale("log")
        for step, color in marks:
            p.vline(step, color)
        self.refresh()


class App_(App):
    CSS = """
    Screen { layout: vertical; }
    #top { height: 1; padding: 0 1; background: $panel; }
    #main { height: 1fr; }
    #side { width: 46; }
    .box { border: round $secondary; padding: 0 1; }
    #specs { height: auto; max-height: 12; }
    #gpu { height: auto; }
    #doctor { height: 1fr; }
    #charts { width: 1fr; }
    .row { height: 1fr; }
    Chart { border: round $primary-darken-2; }
    #log { height: 10; border: round $secondary; }
    #log.hidden { display: none; }
    """
    BINDINGS = [("q", "quit", "quit"), ("c", "check", "ask doctor now"), ("s", "stop", "stop run"),
                ("l", "toggle_log", "log"), ("p", "pause", "pause doctor")]

    def __init__(self, a, state: RunState, tail: StateTail | None, doc: Doctor | None, run_dir: Path):
        super().__init__()
        self.a, self.state, self.tail, self.doc, self.run_dir = a, state, tail, doc, run_dir
        self.checks = Checks(run_dir / "checks.jsonl")
        self.checks.pos = (run_dir / "checks.jsonl").stat().st_size if (run_dir / "checks.jsonl").exists() and not a.attach else 0
        self.seen_version, self.log_written = -1, 0
        self.last_check, self.last_checked_total, self.busy, self.paused = 0.0, -1, False, False
        self.stop_armed = 0.0
        self.spec: dict = {}
        self.static_gpu = specs.gpu()

    def compose(self) -> ComposeResult:
        yield Static(id="top")
        with Horizontal(id="main"):
            with Vertical(id="side"):
                yield Static(id="specs", classes="box")
                yield Static(id="gpu", classes="box")
                yield Static(id="doctor", classes="box")
            with Vertical(id="charts"):
                with Horizontal(classes="row"):
                    yield Chart(id="c0")
                    yield Chart(id="c1")
                with Horizontal(classes="row"):
                    yield Chart(id="c2")
                    yield Chart(id="c3")
        yield RichLog(id="log", max_lines=500, markup=False, wrap=False)
        yield Footer()

    def on_mount(self):
        self.title = f"rundoc · {self.a.run}"
        for i, t in enumerate(("specs", "gpu", "doctor")):
            self.query_one(f"#{t}").border_title = t
        self.query_one("#log").border_title = "log"
        self.set_interval(1.0, self.tick)
        self.set_interval(5.0, self.slow_tick)
        self.slow_tick()

    # ---------------------------------------------------------- periodic

    def slow_tick(self):
        saved = {}
        f = self.run_dir / "specs.json"
        if f.exists():
            try:
                saved = json.loads(f.read_text())
            except json.JSONDecodeError:
                pass
        gp = self.static_gpu[0] if self.static_gpu else {}
        live_gpu = {"gpu": gp.get("name"), "gpu_mem_gb": round(gp["mem_total"] / 1024) if gp.get("mem_total") else None}
        self.spec = specs.merge(saved, specs.from_log(self.state.head), live_gpu)
        lines = specs.spec_lines(self.spec) or ["(no specs yet: the run's banner or RundocCallback provides them)"]
        self.query_one("#specs", Static).update("\n".join(lines))
        self.static_gpu = specs.gpu()
        gtxt = Text()
        if not self.static_gpu:
            gpu_saved = saved.get("gpu_live") or []
            if not gpu_saved:
                gtxt.append("no GPU visible here", style="dim")
                gtxt.append("\n(watching a remote job? the callback reports it)", style="dim")
            self.static_gpu_view(gtxt, gpu_saved)
        else:
            self.static_gpu_view(gtxt, self.static_gpu)
        self.query_one("#gpu", Static).update(gtxt)

    def static_gpu_view(self, t: Text, gs: list[dict]):
        for i, x in enumerate(gs):
            used, tot = x.get("mem_used") or 0, x.get("mem_total") or 1
            u = x.get("util") or 0
            bar = lambda f: "█" * int(f * 10) + "░" * (10 - int(f * 10))  # noqa: E731
            if i:
                t.append("\n")
            t.append(f"{i} {x.get('name', 'gpu')[:20]}  ")
            t.append(f"util {bar(u / 100)} {u:.0f}%  ", style="red" if u < 30 else "green")
            t.append(f"mem {used / 1024:.0f}/{tot / 1024:.0f} GB", style="yellow" if used / tot > 0.95 else "")
            if x.get("temp"):
                t.append(f"  {x['temp']:.0f}°C")

    def tick(self):
        new_checks = self.checks.poll()
        st = self.state
        if st.version != self.seen_version or new_checks:
            self.seen_version = st.version
            self.draw_charts()
            self.draw_doctor()
            self.draw_log()
        self.draw_top()
        if self.doc and not self.paused and not self.busy:
            lines, age, total = self.tail.snapshot()
            fresh = total != self.last_checked_total and time.time() - self.last_check >= self.a.every
            ended = self.tail.ended and total != self.last_checked_total
            # no metrics yet (image build, model download): nothing to judge, so no periodic checks;
            # if the source ends before any metric, one check explains the crash
            started = bool(self.state.rows_copy())
            if lines and ((fresh and started) or ended):
                self.run_check()
        if self.stop_armed and time.time() - self.stop_armed > 3:
            self.stop_armed = 0.0
            self.notify("stop cancelled", timeout=2)

    # ---------------------------------------------------------- drawing

    def draw_top(self):
        st = self.state
        t = Text()
        age = time.time() - st.last_line_at
        if st.finished:
            t.append(" finished ", style="bold reverse blue")
        elif self.tail and self.tail.ended:
            t.append(" log source ended ", style="bold reverse yellow")
        elif age > self.a.stall:
            t.append(f" stalled? no output {dur(age)} ", style="bold reverse yellow")
        else:
            t.append(" running ", style="bold reverse green")
        t.append(f"  {self.a.run}  ", style="bold")
        if st.step is not None:
            tot = st.max_steps or self.spec.get("max_steps")
            t.append(f"step {st.step}" + (f"/{tot} ({100 * st.step / tot:.0f}%)" if tot else ""))
        r = st.rate()
        if r:
            t.append(f"  {r:.2f} it/s" if r >= 1 else f"  {1 / r:.1f} s/it")
        t.append(f"  ETA {dur(st.eta_s())}  elapsed {dur(time.time() - st.started)}")
        nf = st.nonfinite()
        if nf:
            t.append(f"  {nf} nan/inf values", style="bold red")
        if self.paused:
            t.append("  doctor paused", style="yellow")
        self.query_one("#top", Static).update(t)

    def marks(self) -> list[tuple[int, str]]:
        out = []
        for c in self.checks.items:
            v, s = c.get("verdict") or {}, c.get("step")
            if s is None or not v:
                continue
            if v.get("fault", "healthy") != "healthy":
                out.append((s, "red"))
            elif (v.get("forecast") or {}).get("fault", "healthy") != "healthy":
                out.append((s, "orange"))
        return out[-20:]

    def draw_charts(self):
        keys = self.state.keys()
        used, groups = set(), []
        for title, pred, n in GROUPS:
            ks = [k for k in keys if k not in used and pred(k)]
            ks.sort(key=lambda k: (k not in ("loss", "grad_norm", "reward", "learning_rate"), k.startswith("eval_"), len(k)))
            if ks:
                ks = ks[:n]
                used.update(ks)
                groups.append((title, ks))
            if len(groups) == 4:
                break
        marks = self.marks()
        for i in range(4):
            ch = self.query_one(f"#c{i}", Chart)
            ch.display = i < len(groups)
            if i < len(groups):
                title, ks = groups[i]
                ch.draw(title, [(k, *self.state.series(k)) for k in ks], marks if i < 2 else [])

    def draw_doctor(self):
        t = Text()
        if not self.checks.items:
            who = f"{self.doc.backend.name}:{self.doc.backend.model}" if self.doc else "the run's RundocCallback"
            t.append(f"waiting for the first check\n({who}, every {self.a.every:g}s)" if self.doc or self.a.attach
                     else "doctor off (--no-doctor)", style="dim")
            self.query_one("#doctor", Static).update(t)
            return
        c = self.checks.items[-1]
        v = c.get("verdict") or {}
        fault = v.get("fault", "unparseable")
        t.append(f"step {c.get('step') if c.get('step') is not None else '–'}  ", style="dim")
        t.append(f" {fault} ", style="bold reverse " + FAULT_STYLE.get(fault, "red"))
        t.append(f"  {(c.get('t') or '')[11:19]}  {c.get('latency_s') or '?'}s\n", style="dim")
        if v.get("diagnosis"):
            t.append(v["diagnosis"] + "\n")
        if fault != "healthy" and v.get("action"):
            t.append("→ ", style="bold")
            t.append(f"{v['action']}\n", style="bold yellow")
        fc = v.get("forecast") or {}
        if fc:
            ff = fc.get("fault", "healthy")
            sty = "green" if ff == "healthy" else "bold yellow"
            t.append("forecast ", style="dim")
            t.append(f"{ff}", style=sty)
            if ff != "healthy":
                t.append(f"  p={fc.get('probability', '?')}  within {fc.get('horizon_steps', '?')} steps", style=sty)
            t.append("\n")
        t.append("\nhistory\n", style="dim")
        for c in self.checks.items[-12:][::-1]:
            v = c.get("verdict") or {}
            f, ff = v.get("fault", "?"), (v.get("forecast") or {}).get("fault", "healthy")
            t.append(f"{str(c.get('step') if c.get('step') is not None else '–'):>7} ", style="dim")
            t.append(f"{f:<16}", style=FAULT_STYLE.get(f, "red"))
            if ff != "healthy":
                t.append(f" ↗ {ff}", style="yellow")
            t.append("\n")
        self.query_one("#doctor", Static).update(t)

    def draw_log(self):
        log = self.query_one("#log", RichLog)
        with self.state.lock:
            total, tail = self.state.lines, list(self.state.tail)
        new = total - self.log_written
        for ln in tail[-min(new, len(tail)):] if new > 0 else []:
            log.write(ln[:400])
        self.log_written = total

    # ---------------------------------------------------------- doctor

    @work(thread=True, exclusive=True)
    def run_check(self):
        self.busy = True
        try:
            lines, age, total = self.tail.snapshot()
            self.last_check, self.last_checked_total = time.time(), total
            self.doc.check(lines, age, total, self.state.rows_copy())
        finally:
            self.busy = False

    def action_check(self):
        if not self.doc:
            self.notify("no doctor in this view (attached, or --no-doctor)", severity="warning")
        elif self.busy:
            self.notify("a check is already running")
        else:
            self.run_check()
            self.notify("asking the doctor…", timeout=2)

    def action_pause(self):
        self.paused = not self.paused

    def action_toggle_log(self):
        self.query_one("#log").toggle_class("hidden")

    def action_stop(self):
        if not self.stop_armed:
            self.stop_armed = time.time()
            self.notify("press s again within 3 s to stop the run (it saves a checkpoint first)", severity="warning", timeout=3)
            return
        self.stop_armed = 0.0
        now = dt.datetime.now().isoformat(timespec="seconds")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "STOP").write_text(json.dumps({"t": now, "fault": None, "diagnosis": "stopped from rundoc tui", "by": "manual"}))
        with open(self.run_dir / "interventions.jsonl", "a") as f:
            f.write(json.dumps({"t": now, "step": self.state.step, "what": "manual stop from tui", "auto": False}) + "\n")
        msg = "STOP written: a trainer with RundocCallback saves a checkpoint and stops at its next step"
        if self.a.on_stop:
            subprocess.Popen(self.a.on_stop, shell=True)
            msg += f"; ran: {self.a.on_stop}"
        self.notify(msg, severity="error", timeout=8)


# ------------------------------------------------------------------ entry


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rundoc tui")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--file")
    src.add_argument("--cmd")
    src.add_argument("--stdin", action="store_true")
    ap.add_argument("--run", "--name", dest="run", default=None)
    add_backend_args(ap)
    ap.add_argument("--no-doctor", action="store_true", help="just monitor; no LLM calls")
    ap.add_argument("--every", type=float, default=60, help="seconds between doctor checks while new lines arrive")
    ap.add_argument("--auto-stop", type=int, nargs="?", const=2, default=0, metavar="N")
    ap.add_argument("--on-stop", default=None, help="shell command to run when you stop from the TUI, e.g. 'modal app stop -y ap-XXXX'")
    ap.add_argument("--stall", type=float, default=300, help="seconds without output before the run shows as stalled")
    a = ap.parse_args(argv)
    a.attach = not (a.file or a.cmd or a.stdin)
    if a.attach and not a.run:
        ap.error("give a source (--stdin/--file/--cmd) or --run NAME to attach to a RundocCallback run")
    a.run = a.run or "job"
    run_dir = RUNS_DIR / a.run

    state = RunState()
    tail = StateTail(state)
    doc = None
    if a.attach:  # the callback writes log.txt and checks.jsonl; we only read
        a.file = str(run_dir / "log.txt")
    elif not a.no_doctor:
        doc = Doctor(a.run, backends.make(a.backend, a.model, a.endpoint), quiet=True, auto_stop=a.auto_stop)

    if a.file:
        tail.follow_file(a.file)
    elif a.cmd:
        p = subprocess.Popen(a.cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail.follow_stream(p.stdout)
    else:  # the pipe is our data; give the keyboard (fd 0) back to the terminal for Textual
        data = os.fdopen(os.dup(0), errors="ignore")
        tty = os.open("/dev/tty", os.O_RDONLY)
        os.dup2(tty, 0)
        sys.stdin = open(0, closefd=False)
        tail.follow_stream(data)
    App_(a, state, tail, doc, run_dir).run()
    if doc:
        print(f"[rundoc] checks saved to {doc.dir}/checks.jsonl; tokens in={doc.backend.usage_in} out={doc.backend.usage_out}")


if __name__ == "__main__":
    main()
