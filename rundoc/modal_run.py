"""rundoc modal: run one Modal job with rundoc around it, from preflight to post-run report.

  rundoc modal train_modal.py::sft --run sft3 --goal "shorter code, same pass@1, works on HumanEval prompts"
  rundoc modal train_modal.py::sft --run sft3 --data sample.jsonl --auto-stop -- --epochs 2

Before: preflight (rules + the doctor) on the script. High-severity problems stop the launch unless
        you confirm, or pass --yes. This is the cheapest place to catch a bad run: no GPU yet.
During: launches `modal run --detach`, follows its output, and checks it like `rundoc watch`. With
        --auto-stop, a stop sets a flag in the Modal Dict `rundoc-stop`. A trainer using
        ModalStopCallback (rundoc.callback) sees it, saves a checkpoint and exits. If the job is still
        running after --grace seconds, `modal app stop` ends it without a checkpoint.
After:  wall time, GPU and an estimated cost, the best eval step against the step you ended on, and
        everything saved under ~/.rundoc/runs/<run>/ (run.json, preflight.json, checks.jsonl, summary.json).

Arguments after `--` go to the Modal function (modal run FILE::FN -- ARGS).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from . import backends, preflight
from .watch import Doctor, Tail, _dur, add_backend_args, run_loop

STOP_DICT = "rundoc-stop"
APP_ID = re.compile(r"\b(ap-[A-Za-z0-9]{8,})\b")

# Approximate Modal list prices, USD per GPU-hour (GPU only; CPU and memory are extra).
# Override with --usd-per-hour when they change.
GPU_USD_HOUR = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "A10": 1.10, "L40S": 1.95, "A100": 2.10,
                "A100-40GB": 2.10, "A100-80GB": 2.50, "H100": 3.95, "H200": 4.54, "B200": 6.25}

PUT = ("import json, sys, modal\n"
       "d = modal.Dict.from_name(sys.argv[1], create_if_missing=True)\n"
       "d[sys.argv[2]] = json.loads(sys.argv[3])\n")


def modal_python() -> str | None:
    """A Python that can import modal: this one, or the one the `modal` CLI runs on."""
    try:
        import modal  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    cli = shutil.which("modal")
    if cli:
        with open(cli, "rb") as f:
            first = f.readline().decode(errors="ignore").strip()
        if first.startswith("#!") and "python" in first:
            return first[2:].strip().split()[0]
    return None


def set_stop_flag(run: str, info: dict) -> bool:
    py = modal_python()
    if not py:
        return False
    r = subprocess.run([py, "-c", PUT, STOP_DICT, run, json.dumps(info)], capture_output=True, text=True, timeout=60)
    return r.returncode == 0


def _g(x) -> str:
    return f"{x:.4g}"


def best_eval(rows: list[dict]) -> dict | None:
    """The best eval point vs the last one, for the 'which checkpoint should you keep' note."""
    key = next((k for k in ("eval_loss",) if any(k in r for r in rows)), None)
    if not key:
        key = next((k for r in rows for k in r if k.startswith("eval_") and "loss" in k), None)
    if not key:
        return None
    pts = [(r.get("step"), r[key]) for r in rows if key in r]
    if len(pts) < 2:
        return None
    pts = [(int(st) if st is not None else None, v) for st, v in pts]
    best = min(pts, key=lambda p: p[1])
    last = pts[-1]
    worse = (last[1] - best[1]) / abs(best[1]) if best[1] else 0.0
    return {"metric": key, "best_step": best[0], "best": best[1], "last_step": last[0], "last": last[1],
            "last_vs_best": round(worse, 4)}


def summarize(run: str, doc: Doctor, tail: Tail, started: float, gpu: str | None, n_gpu: int,
              usd_hour: float | None, app_id: str | None, rc: int | None, pre: dict | None) -> dict:
    wall = time.time() - started
    rate = usd_hour if usd_hour is not None else GPU_USD_HOUR.get(gpu or "")
    cost = round(rate * n_gpu * wall / 3600, 2) if rate else None
    rows = tail.state.rows_copy()
    be = best_eval(rows)
    notes = []
    if be and be["best_step"] != be["last_step"] and be["last_vs_best"] > 0.02:
        notes.append(f"{be['metric']} was best at step {be['best_step']} ({be['best']:.4g}) and ended "
                     f"{be['last_vs_best']:.0%} worse at step {be['last_step']} ({be['last']:.4g}). "
                     "The run went past its best point: keep the best checkpoint, or stop near that step next time.")
    from .inputs import plateau
    flat_at = None
    for i, r in enumerate(rows):
        pl = plateau(rows[:i + 1]) if any(k.startswith(("eval", "test", "val")) for k in r) else None
        if pl and pl["flat"]:
            flat_at = pl
            break
    if flat_at:
        end = plateau(rows)
        last = max((r["step"] for r in rows if isinstance(r.get("step"), (int, float))), default=None)
        if last:
            frac = 1 - flat_at["last_step"] / last
            notes.append(f"{flat_at['key']} stopped making clear gains around step {int(flat_at['last_step'])} "
                         f"({_g(flat_at['now'])} then, {_g(end['now'])} at the end); {frac:.0%} of the steps came "
                         "after that. Next time, decide whether that extra is worth its cost, or stop there.")
    if pre and pre.get("eval_measures_goal") is False:
        notes.append("Preflight said the eval does not measure the goal, so a good eval_loss here does not "
                     "mean the goal was met. Check it with the goal's own eval.")
    last = None
    try:
        with open(doc.dir / "checks.jsonl") as f:
            *_, tail_line = f
            last = json.loads(tail_line).get("verdict")
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    s = {"run": run, "app_id": app_id, "exit_code": rc, "wall_s": round(wall), "gpu": gpu, "n_gpu": n_gpu,
         "usd_estimate": cost, "best_eval": be, "final_verdict": last, "stopped_by_rundoc": doc.stopped,
         "notes": notes, "doctor_tokens": {"in": doc.backend.usage_in, "out": doc.backend.usage_out}}
    (doc.dir / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def print_summary(s: dict, say):
    cost = f", about ${s['usd_estimate']:.2f} GPU" if s["usd_estimate"] is not None else ""
    say(f"{s['run']} finished in {_dur(s['wall_s'])} on {s['n_gpu']}x {s['gpu'] or '?'}{cost}"
        + (" (stopped by rundoc)" if s["stopped_by_rundoc"] else ""))
    if s["final_verdict"]:
        v = s["final_verdict"]
        say(f"last check: {v.get('fault')} - {v.get('diagnosis', '')}")
    for n in s["notes"]:
        say(f"note: {n}")


def _update_meta(doc: Doctor, **kw):
    p = doc.dir / "run.json"
    try:
        meta = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        meta = {}
    meta.update({k: v for k, v in kw.items() if v is not None})
    p.write_text(json.dumps(meta, indent=1))


def main(argv=None):
    argv = list(sys.argv[2:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="rundoc modal")
    ap.add_argument("target", help="script.py::function, as for `modal run`")
    ap.add_argument("--run", help="run name (default: the function name plus a timestamp)")
    preflight.add_args(ap)
    add_backend_args(ap)
    ap.add_argument("--yes", action="store_true", help="launch even if preflight finds high-severity problems")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--every", type=float, default=60, help="seconds between checks when new lines arrive")
    ap.add_argument("--stall-check", type=float, default=600)
    ap.add_argument("--auto-stop", type=int, nargs="?", const=2, default=0, metavar="N",
                    help="stop after N stop-type verdicts in a row (default 2)")
    ap.add_argument("--grace", type=float, default=600,
                    help="after a stop, seconds to wait for the trainer to checkpoint before `modal app stop`")
    ap.add_argument("--usd-per-hour", type=float, help="GPU price per GPU-hour, if not in the built-in table")
    ap.add_argument("--discord", default=os.environ.get("RUNDOC_DISCORD_WEBHOOK") or backends._env("RUNDOC_DISCORD_WEBHOOK"))
    a = ap.parse_args(argv)

    path, fn = preflight.split_target(a.target)
    run = a.run or f"{fn or path.stem}-{time.strftime('%m%d-%H%M')}"
    be = backends.make(a.backend, a.model, a.endpoint)
    src = path.read_text()
    gpu, n_gpu = preflight.gpu_of(preflight.scan_script(src, fn), fn)

    pre = None
    if not a.skip_preflight:
        pre = preflight.review(a.target, a.goal, a.data, None if a.no_llm else be, deps=a.deps is not False)
        print(preflight.report(pre), flush=True)
        preflight.save(pre, run)
        high = [x for x in pre["issues"] if x.get("severity") == "high"]
        if pre["verdict"] != "go" and high and not a.yes:
            if not sys.stdin.isatty():
                raise SystemExit("[rundoc] preflight found high-severity problems; fix them or pass --yes")
            if input("[rundoc] launch anyway? [y/N] ").strip().lower() != "y":
                raise SystemExit("[rundoc] not launched")

    doc = Doctor(run, be, a.discord, auto_stop=a.auto_stop, goal=a.goal)
    _update_meta(doc, target=a.target, goal=a.goal, gpu=gpu, n_gpu=n_gpu, launcher="modal",
                 preflight=pre["verdict"] if pre else None)
    tail = Tail()
    app = {"id": None}
    cmd = ["modal", "run", "--detach", a.target, *extra]
    doc.say(f"launching: {' '.join(cmd)}")
    doc.say(f"live dashboard, in another terminal: rundoc tui --run {run}")
    started = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env={**os.environ, "PYTHONUNBUFFERED": "1", "RUNDOC_RUN": run})

    log = open(doc.dir / "log.txt", "a")  # `rundoc tui --run NAME` follows this file and checks.jsonl

    def pump():
        for line in iter(proc.stdout.readline, ""):
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
            if not app["id"] and (m := APP_ID.search(line)):
                app["id"] = m.group(1)
                _update_meta(doc, app_id=app["id"])
            tail.push(line)
        tail.ended = True
    threading.Thread(target=pump, daemon=True).start()

    def stop_hook(info: dict):
        if set_stop_flag(run, info):
            doc.say(f"stop flag set in Modal Dict '{STOP_DICT}' (key {run}); waiting up to {_dur(a.grace)} for a checkpoint")
        else:
            doc.say("could not reach Modal to set the stop flag")

        def hard_stop():
            deadline = time.time() + a.grace
            while time.time() < deadline and proc.poll() is None:
                time.sleep(5)
            if proc.poll() is None and app["id"]:
                doc.say(f"still running after {_dur(a.grace)}: modal app stop {app['id']} (no checkpoint)")
                subprocess.run(["modal", "app", "stop", "-y", app["id"]])
        threading.Thread(target=hard_stop, daemon=True).start()
    doc.stop_hook = stop_hook

    try:
        run_loop(doc, tail, a.every, a.stall_check)
    except KeyboardInterrupt:
        doc.say(f"stopped watching. The job keeps running (detached){': ' + app['id'] if app['id'] else ''}")
    rc = proc.poll()
    s = summarize(run, doc, tail, started, gpu, n_gpu, a.usd_per_hour, app["id"], rc, pre)
    print_summary(s, doc.say)
    doc.say(f"records in {doc.dir}")
