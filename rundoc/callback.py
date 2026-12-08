"""Plug the doctor into a training loop.

    from rundoc.callback import RundocCallback
    trainer = Trainer(..., callbacks=[RundocCallback(run="sft2", backend="openrouter")])

Works with any Hugging Face Trainer, including TRL's trainers and Halo's SFT script. The callback
keeps the run's log lines (metrics dicts as the Trainer prints them) and, every `every` seconds,
asks the doctor in a background thread, so training never waits on it. Only rank 0 checks.

Auto-stop: RundocCallback(..., auto_stop=2) stops after 2 stop-type verdicts in a row (2 rather
than 1, so a single false alarm never kills a run). The doctor writes ~/.rundoc/runs/<run>/STOP;
every rank polls that file, saves a checkpoint at the current step and stops together. A
separate `rundoc watch --auto-stop` or `rundoc stop <run>` can trigger the same stop.
"""
from __future__ import annotations

import json
import threading
import time

from . import backends, specs
from .inputs import fmt_entry
from .watch import Doctor, Tail

try:
    from transformers import TrainerCallback
except ImportError:  # the rest of rundoc works without transformers
    TrainerCallback = object


class RundocCallback(TrainerCallback):
    def __init__(self, run: str, backend: str = "local", model: str | None = None, every: float = 60,
                 discord: str | None = None, auto_stop: int = 0, save_on_stop: bool = True,
                 stop_on_fault: bool = False):
        if stop_on_fault and not auto_stop:  # old flag: stop on the first stop-type verdict
            auto_stop = 1
        self.doc = Doctor(run, backends.make(backend, model), discord or backends._env("RUNDOC_DISCORD_WEBHOOK"),
                          auto_stop=auto_stop)
        self.tail = Tail()
        self.every, self.save_on_stop = every, save_on_stop
        self.last, self.busy, self.done = 0.0, False, False
        self.stop_file = self.doc.dir / "STOP"
        if self.stop_file.exists():  # left over from an earlier run with this name: don't stop a fresh run
            self.stop_file.rename(self.doc.dir / f"STOP.{int(time.time())}")

    def _check_async(self):
        if self.busy:
            return
        self.busy = True
        lines, age, total = self.tail.snapshot()

        def run():
            try:
                self.doc.check(lines, age, total, self.tail.state.rows_copy())
            finally:
                self.busy = False
        threading.Thread(target=run, daemon=True).start()

    def _keep(self, line: str):
        """Doctor tail + runs/<run>/log.txt, which `rundoc tui --run NAME` follows."""
        self.tail.push(line)
        try:
            with open(self.doc.dir / "log.txt", "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def on_train_begin(self, args, state, control, model=None, train_dataloader=None, **kw):
        if not state.is_world_process_zero:
            return
        try:
            s = specs.from_trainer(args, state, model, train_dataloader)
            gs = specs.gpu()
            if gs:
                s.update(gpu=f"{len(gs)}x {gs[0]['name']}" if len(gs) > 1 else gs[0]["name"],
                         gpu_mem_gb=round(gs[0]["mem_total"] / 1024) if gs[0].get("mem_total") else None)
            (self.doc.dir / "specs.json").write_text(json.dumps(s, indent=1, default=str))
            (self.doc.dir / "log.txt").write_text("")  # a fresh run under this name starts a fresh log
        except Exception as e:  # noqa: BLE001  never break training over specs
            self.doc.say(f"spec collection failed: {e}")

    def on_log(self, args, state, control, logs=None, **kw):
        if not state.is_world_process_zero or not logs:
            return
        # same normalised shape as trainer_state.json entries in the training data (rundoc.inputs)
        self._keep(fmt_entry({**logs, "step": state.global_step}))
        if time.time() - self.last >= self.every:
            self.last = time.time()
            self._check_async()

    def on_step_end(self, args, state, control, **kw):
        # every rank checks, so all of them stop on the same step (no DDP hang)
        if self.done or not self.stop_file.exists():
            return
        self.done = True
        try:
            info = json.loads(self.stop_file.read_text())
        except Exception:  # noqa: BLE001
            info = {}
        if self.save_on_stop:
            control.should_save = True
        control.should_training_stop = True
        if state.is_world_process_zero:
            self.tail.push(f"rundoc stop at step {state.global_step}: {info.get('fault', 'requested')}"
                           + (" (saving checkpoint)" if self.save_on_stop else ""))
            self.doc.say(f"stopping at step {state.global_step}" + (", checkpoint will be saved" if self.save_on_stop else ""))

    def on_train_end(self, args, state, control, **kw):
        if state.is_world_process_zero:
            self._keep(f"training finished at step {state.global_step}")
            lines, age, total = self.tail.snapshot()
            self.doc.check(lines, age, total, self.tail.state.rows_copy())


class ModalStopCallback(TrainerCallback):
    """The in-container half of `rundoc modal --auto-stop`: no doctor, no API key, just a listener.

        from rundoc.callback import ModalStopCallback
        trainer = Trainer(..., callbacks=[ModalStopCallback(run=run)])

    `run` must equal the `--run` name given to `rundoc modal`. The container does not inherit your
    local environment, so pass it in as a function argument (rundoc modal f.py::sft --run X -- --run X).

    `rundoc modal` watches the job from your machine. When it decides to stop, it sets
    modal.Dict("rundoc-stop")[run]. Every rank polls that key (at most every `poll_s` seconds), so
    all ranks save a checkpoint and stop on the same step. Put output_dir on a mounted Volume and
    commit it after training, or the checkpoint dies with the container.
    """

    def __init__(self, run: str, poll_s: float = 15, save_on_stop: bool = True, dict_name: str = "rundoc-stop"):
        import modal
        self.run, self.poll_s, self.save_on_stop = run, poll_s, save_on_stop
        self.flags = modal.Dict.from_name(dict_name, create_if_missing=True)
        self.last, self.done = 0.0, False

    def on_train_begin(self, args, state, control, **kw):
        if state.is_world_process_zero:
            try:
                self.flags.pop(self.run, None)  # a flag left over from an earlier run with this name
            except Exception:  # noqa: BLE001
                pass

    def on_step_end(self, args, state, control, **kw):
        if self.done or time.time() - self.last < self.poll_s:
            return
        self.last = time.time()
        try:
            info = self.flags.get(self.run)
        except Exception:  # noqa: BLE001  never break training over the flag
            return
        if not info:
            return
        self.done = True
        if self.save_on_stop:
            control.should_save = True
        control.should_training_stop = True
        if state.is_world_process_zero:
            print(f"[rundoc] stop at step {state.global_step}: {info.get('fault', 'requested')}"
                  + (" (saving checkpoint)" if self.save_on_stop else ""), flush=True)
