"""Plug the doctor into a training loop.

    from rundoc.callback import RundocCallback
    trainer = Trainer(..., callbacks=[RundocCallback(run="sft2", backend="openrouter")])

Works with any Hugging Face Trainer, including TRL's trainers and Halo's SFT script. The callback
keeps the run's log lines (metrics dicts as the Trainer prints them) and, every `every` seconds,
asks the doctor in a background thread, so training never waits on it. Only rank 0 checks.
"""
from __future__ import annotations

import threading
import time

from . import backends
from .watch import Doctor, Tail

try:
    from transformers import TrainerCallback
except ImportError:  # the rest of rundoc works without transformers
    TrainerCallback = object


class RundocCallback(TrainerCallback):
    def __init__(self, run: str, backend: str = "local", model: str | None = None, every: float = 60,
                 discord: str | None = None, stop_on_fault: bool = False):
        self.doc = Doctor(run, backends.make(backend, model), discord or backends._env("RUNDOC_DISCORD_WEBHOOK"))
        self.tail = Tail()
        self.every, self.stop_on_fault = every, stop_on_fault
        self.last, self.busy, self.stop_requested = 0.0, False, False

    def _check_async(self):
        if self.busy:
            return
        self.busy = True
        lines, age, total = self.tail.snapshot()

        def run():
            try:
                v = self.doc.check(lines, age, total)
                if v and self.stop_on_fault and str(v.get("action", "")).startswith("stop"):
                    self.stop_requested = True
            finally:
                self.busy = False
        threading.Thread(target=run, daemon=True).start()

    def on_log(self, args, state, control, logs=None, **kw):
        if not state.is_world_process_zero or not logs:
            return
        self.tail.push(str({k: (round(v, 6) if isinstance(v, float) else v) for k, v in logs.items()}))
        if time.time() - self.last >= self.every:
            self.last = time.time()
            self._check_async()
        if self.stop_requested:
            control.should_training_stop = True

    def on_train_end(self, args, state, control, **kw):
        if state.is_world_process_zero:
            self.tail.push(f"training finished at step {state.global_step}")
            lines, age, total = self.tail.snapshot()
            self.doc.check(lines, age, total)
