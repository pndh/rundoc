"""Simulate training/eval job logs with labelled faults.

Each example is a realistic raw log tail (several log formats, real noise lines from our own
runs) plus the fault label, the raw lines that show the fault, and a diagnosis sentence that
quotes the numbers. Labels are exact because we inject the faults ourselves.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import random
import re
from pathlib import Path

from .digest import digest, evidence_lines, render

DATA = Path(__file__).resolve().parent.parent / "data"
_ALL_NOISE: list[str] = json.loads((DATA / "noise_lines.json").read_text())
_SETUP = re.compile(r"^\s*\+ |Downloading|Downloaded|Copying|Loading|Installed|Resolved|Prepared|Building|Using |\d+%\|")
SETUP_NOISE = [s for s in _ALL_NOISE if _SETUP.search(s)]          # install/download/loading: start of a job only
REAL_NOISE = [s for s in _ALL_NOISE if not _SETUP.search(s)]       # runtime INFO/WARN lines

TRAIN_FORMATS = ["halo", "hf", "plain", "json", "tqdm"]
HELDOUT_FORMATS = ["kvlog"]

TRAIN_FAULTS = {
    "sft": ["divergence_nan", "loss_spike", "grad_explosion", "overfitting", "oom",
            "stalled", "job_terminated", "silent_save_failure"],
    "rl": ["divergence_nan", "grad_explosion", "collapse", "reward_hacking", "oom",
           "stalled", "job_terminated", "silent_save_failure"],
    "eval": ["noisy_eval_win", "eval_truncation", "collapse", "oom", "stalled", "job_terminated"],
}

GENERIC_NOISE = [
    "{ts} WARNING torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly.",
    "{ts} INFO accelerate: Gradient accumulation steps: {n}",
    "{ts} WARNING transformers: `use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`.",
    "wandb: Syncing run {word}-{word}-{n}",
    "{ts} INFO dataloader: prefetching {n} batches",
    "{ts} WARNING urllib3: Retrying (Retry(total=4)) after connection broken; request succeeded on retry",
    "{ts} INFO memory: allocated {g:.1f} GB, reserved {g2:.1f} GB",
    "{ts} INFO throughput: {n} tokens/s",
    "NCCL INFO Channel 0{n}/0 : 0[0] -> 1[1] via P2P/CUMEM",
    "{ts} WARNING tokenizers: The current process just got forked, after parallelism has already been used.",
    "{ts} INFO scheduler: cosine schedule, warmup {n} steps",
    "[rank0]: {ts} heartbeat ok",
]
WORDS = ["amber", "brisk", "cedar", "delta", "ember", "frost", "glade", "harbor", "ivory", "juniper"]
HEALTHY_SAMPLES = [
    "Let x be the number of apples. Then 3x + 4 = 19, so x = 5.",
    "First compute the discriminant: b^2 - 4ac = 49 - 24 = 25.",
    "The function is increasing on (0, 2) because f'(x) > 0 there.",
    "We split the sum into even and odd terms and pair them up.",
    "Using the triangle inequality, |a + b| <= |a| + |b| = 7.",
    "Count the cases where the first digit is 1, then 2, then 3.",
    "def solve(n):\\n    return sum(range(1, n + 1))",
    "The customer asked for a refund; I first look up the order id.",
]
DEGENERATE = ["---", "--- --- ---", "the the the the the", "", "\\boxed{0}", "...", "I I I I I I"]


def _ts(t: dt.datetime, style: str) -> str:
    return {
        "halo": t.strftime("%m/%d/%Y %H:%M:%S"),
        "iso": t.strftime("%Y-%m-%d %H:%M:%S"),
        "vllm": t.strftime("%m-%d %H:%M:%S"),
    }[style]


def _noise(rng: random.Random, t: dt.datetime, setup: bool = False) -> str:
    if setup or rng.random() < 0.6:
        s = rng.choice(SETUP_NOISE if setup and rng.random() < 0.6 else REAL_NOISE)
        s = re.sub(r"\d\d/\d\d/\d{4} \d\d:\d\d:\d\d", _ts(t, "halo"), s)
        s = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", _ts(t, "iso"), s)
        s = re.sub(r"(INFO|WARNING) \d\d-\d\d \d\d:\d\d:\d\d", lambda m: f"{m.group(1)} {_ts(t, 'vllm')}", s)
        return s
    return rng.choice(GENERIC_NOISE).format(
        ts=_ts(t, "iso"), n=rng.randint(2, 4096), word=rng.choice(WORDS),
        g=rng.uniform(10, 70), g2=rng.uniform(70, 79))


def _num(x: float, sig: int = 4) -> str:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "nan" if math.isnan(x) else "inf"
    if x == 0:
        return "0"
    return f"{x:.{sig}g}"


def _metrics_line(fmt: str, step: int, total: int, m: dict, t: dt.datetime, rng: random.Random) -> str:
    if fmt == "halo":
        body = ", ".join(f"'{k}': '{_num(v)}'" for k, v in m.items())
        pre = rng.choice(["", " " * 45 + "[A", ""])
        return f"{pre}{{{body}}}"
    if fmt == "hf":
        body = ", ".join(f"'{k}': {_num(v)}" for k, v in m.items())
        return f"{{{body}}}"
    if fmt == "plain":
        return f"step {step}/{total} | " + " | ".join(f"{k} {_num(v)}" for k, v in m.items())
    if fmt == "json":
        return json.dumps({"step": step, **{k: (_num(v) if isinstance(v, float) and not math.isfinite(v) else round(v, 6)) for k, v in m.items()}})
    if fmt == "tqdm":
        pct = int(100 * step / max(total, 1))
        bar = "█" * (pct // 10) + " " * (10 - pct // 10)
        short = ", ".join(f"{k.split('/')[-1][:12]}={_num(v, 3)}" for k, v in list(m.items())[:5])
        el = int((t - t.replace(hour=0, minute=0, second=0)).total_seconds()) % 3600
        return f"Epoch 0: {pct:3d}%|{bar}| {step}/{total} [{el // 60:02d}:{el % 60:02d}<??:??, {short}]"
    if fmt == "kvlog":
        return f"{_ts(t, 'iso')} INFO trainer: step={step} " + " ".join(f"{k}={_num(v)}" for k, v in m.items())
    raise ValueError(fmt)


class Log:
    """Raw log under construction: lines plus the indices flagged as fault evidence."""

    def __init__(self, rng: random.Random, start: dt.datetime):
        self.rng, self.t, self.lines, self.flag = rng, start, [], set()

    def add(self, s: str, flag: bool = False):
        if flag:
            self.flag.add(len(self.lines))
        self.lines.append(s)

    def noise(self, p: float):
        while self.rng.random() < p:
            self.add(_noise(self.rng, self.t))
            p *= 0.5


# ---------------------------------------------------------------------------------------
# Training jobs (SFT and RL)
# ---------------------------------------------------------------------------------------

def _names(rng: random.Random, job: str) -> dict:
    if job == "sft":
        return {"lr": rng.choice(["learning_rate", "lr"])}
    return {
        "lr": rng.choice(["learning_rate", "lr"]),
        "reward": rng.choice(["reward", "rewards/mean", "reward_mean"]),
        "len": rng.choice(["completion_length", "completion_len"]),
        "acc": rng.choice(["heldout_acc", "eval_accuracy", "eval_acc"]),
    }


def sim_train(rng: random.Random, job: str, fmt: str, fault: str) -> dict:
    n_total = rng.randint(60, 400)                      # log points in the full run
    every = rng.choice([1, 5, 10, 10, 20, 25, 50])      # optimizer steps per log point
    total = n_total * every
    sec = rng.uniform(3, 60) * every / 10               # seconds per log point
    eval_every = rng.randint(2, 6) if fault in ("overfitting", "reward_hacking") else rng.randint(4, 15)
    save_every = rng.randint(10, 40)
    nm = _names(rng, job)

    dynamic = fault in ("divergence_nan", "loss_spike", "grad_explosion", "overfitting", "collapse", "reward_hacking")
    vis = {"divergence_nan": rng.randint(1, 4), "loss_spike": rng.randint(3, 7),
           "grad_explosion": rng.randint(4, 8), "overfitting": eval_every * rng.randint(3, 5),
           "collapse": rng.randint(4, 9), "reward_hacking": eval_every * rng.randint(3, 5)}.get(fault, 0)
    if fault == "healthy":
        cut = rng.randint(12, n_total)
        onset = None
    else:
        onset = rng.randint(10, max(11, n_total - vis - 1))
        cut = onset + vis if dynamic else onset
    if fault in ("overfitting", "reward_hacking"):
        onset -= onset % eval_every                     # align onset with an eval point

    start = dt.datetime(2026, rng.randint(1, 11), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59))
    L = Log(rng, start)
    for _ in range(rng.randint(3, 10)):
        L.add(_noise(rng, L.t, setup=True))

    # trajectories
    l0, linf = rng.uniform(1.0, 3.0), rng.uniform(0.15, 0.9)
    tau = rng.uniform(0.08, 0.4) * n_total
    sig = rng.uniform(0.02, 0.07)
    g0 = rng.uniform(0.2, 3.0)
    peak = rng.choice([5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4])
    warm = max(1, int(rng.uniform(0.02, 0.1) * n_total))
    r0 = rng.uniform(0.1, 0.5); r1 = min(0.9, r0 + rng.uniform(0.05, 0.25))
    a0 = rng.uniform(25, 60); a_gain = rng.uniform(0, 6)
    ent0, len0 = rng.uniform(0.4, 1.2), rng.uniform(250, 2500)
    gap = rng.uniform(0.02, 0.15)
    g_mult = rng.uniform(1.4, 2.2)
    collapse_len = rng.choice([rng.uniform(2, 6), 4096.0])
    degenerate = rng.choice(DEGENERATE)
    benign_blip = rng.random() < 0.3 and fault == "healthy"
    blip_at = rng.randint(1, max(1, cut - 1))
    epochs = rng.choice([1, 2, 3])

    best_eval, eval_hist, acc_hist, rew_hist = None, [], [], []
    ev_from: dict[str, object] = {}

    for i in range(cut + 1):
        L.t += dt.timedelta(seconds=sec * rng.uniform(0.85, 1.15))
        step = (i + 1) * every
        j = None if onset is None else i - onset
        on = j is not None and j >= 0 and dynamic
        lr = peak * min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * i / n_total))
        smooth = linf + (l0 - linf) * math.exp(-i / tau)
        loss = smooth * (1 + rng.gauss(0, sig))
        gn = g0 * (0.4 + 0.6 * math.exp(-i / tau)) * math.exp(rng.gauss(0, 0.2))
        if benign_blip and i == blip_at:
            loss *= 1.25; gn *= 2.0
        flag = False
        m: dict[str, float] = {}

        if job == "rl":
            rew = r0 + (r1 - r0) * (1 - math.exp(-i / tau)) + rng.gauss(0, 0.03)
            rstd = rng.uniform(0.25, 0.45) * (1 - 0.2 * i / n_total)
            kl = 0.001 + 0.03 * (i / n_total) * rng.uniform(0.5, 1.5)
            ent = ent0 * (1 - 0.3 * i / n_total) * math.exp(rng.gauss(0, 0.05))
            clen = len0 * math.exp(rng.gauss(0, 0.08))
            loss = rng.gauss(0, 0.05); gn = gn * 0.2
            if on and fault == "collapse":
                k = min(1.0, (j + 1) / 3)
                clen = clen * (1 - k) + collapse_len * k
                ent = ent * (0.3 ** (j + 1)) + 0.005
                rstd = rstd * (0.25 ** (j + 1)) + 0.002
                flag = True
            if on and fault == "reward_hacking":
                rew = min(0.99, rew + (0.97 - rew) * min(1.0, (j + 1) / (vis * 0.6))) + rng.gauss(0, 0.01)
                flag = True
            m[nm["reward"]] = rew
            m["reward_std"] = rstd
            m["kl"] = kl
            m["entropy"] = ent
            m[nm["len"]] = clen
            rew_hist.append(rew)

        if on and fault == "divergence_nan":
            if j < 1:
                loss *= rng.uniform(3, 8); gn *= rng.uniform(20, 200)
            else:
                loss = float("nan"); gn = rng.choice([float("nan"), float("inf")])
            flag = True
        if on and fault == "loss_spike" and j <= (1 if rng.random() < 0.3 else 0):
            loss *= rng.uniform(4, 12) if job == "sft" else 1; gn *= rng.uniform(15, 80)
            flag = True
        if on and fault == "grad_explosion":
            gn *= g_mult ** (j + 1)
            loss = abs(loss) * (1 + 0.06 * (j + 1) ** 1.3) if job == "sft" else loss * (1 + j)
            flag = True
        if on and fault == "overfitting":
            loss = max(0.01, loss * (0.85 ** (j / eval_every + 1)))

        m = {"loss": loss, "grad_norm": gn, nm["lr"]: lr, **m, "epoch": round(step / max(total, 1) * epochs, 3)}
        L.add(_metrics_line(fmt, step, total, m, L.t, rng), flag)
        if j is not None and j == 0 and dynamic:
            ev_from["first"] = (step, loss, gn)
        ev_from["last"] = (step, loss, gn)

        if job == "rl" and rng.random() < 0.25:
            s = degenerate if (on and fault == "collapse") else rng.choice(HEALTHY_SAMPLES)
            L.add(f"sample[step {step}]: {s!r}", on and fault == "collapse")

        if (i + 1) % eval_every == 0:
            if job == "sft":
                ev = smooth + gap + rng.gauss(0, 0.004)
                if fault == "overfitting" and on:
                    base = eval_hist[-1] if eval_hist else ev
                    ev = base + rng.uniform(0.03, 0.10)
                elif eval_hist and fault == "healthy":
                    ev = min(ev, eval_hist[-1] + rng.uniform(-0.01, 0.012))
                eval_hist.append(ev)
                L.add(_metrics_line(fmt, step, total, {"eval_loss": ev, "eval_runtime": rng.uniform(5, 90)}, L.t, rng),
                      fault == "overfitting" and on)
            else:
                acc = a0 + a_gain * (1 - math.exp(-i / tau)) + rng.gauss(0, 1.0)
                if fault == "reward_hacking" and on:
                    base = acc_hist[-1] if acc_hist else acc
                    acc = base - rng.uniform(1.5, 4.0)
                acc_hist.append(acc)
                L.add(_metrics_line(fmt, step, total, {nm["acc"]: round(acc, 1), "eval_n": rng.choice([64, 128, 200])}, L.t, rng),
                      fault == "reward_hacking" and on)
            L.t += dt.timedelta(seconds=rng.uniform(5, 90))

        if (i + 1) % save_every == 0 and not (fault == "silent_save_failure" and i >= (onset or 10**9)):
            L.add(f"Saving model checkpoint to /work/out/checkpoint-{step}")
            if rng.random() < 0.5:
                L.add(rng.choice([f"Upload complete: checkpoint-{step} (12 files)", f"synced checkpoint-{step} to hub"]))
        L.noise(rng.uniform(0.2, 0.9))

    step_now = (cut + 1) * every
    age = rng.uniform(0, 2.5) * sec
    diag = _train_end(rng, L, job, fault, step_now, sec, ev_from, eval_hist, acc_hist, rew_hist, nm)
    if fault == "stalled":
        age = rng.uniform(max(15 * 60, 30 * sec), 4 * 3600)
        diag = diag.format(age=_dur(age))
    return {"log": L, "age": age, "diag": diag}


def _dur(s: float) -> str:
    return f"{s / 3600:.1f} h" if s >= 5400 else f"{s / 60:.0f} min" if s >= 90 else f"{s:.0f} s"


def _train_end(rng, L: Log, job, fault, step, sec, ev, eval_hist, acc_hist, rew_hist, nm) -> str:
    if fault == "healthy":
        if job == "rl" and rew_hist:
            return f"Reward {rew_hist[0]:.2f}→{rew_hist[-1]:.2f} with held-out accuracy steady; no issues at step {step}."
        return f"Loss falling normally and grad norm stable through step {step}; no issues."
    if fault == "divergence_nan":
        s0, l0_, g0_ = ev["first"]
        return f"Loss blew up at step {s0} (grad norm {_num(g0_, 3)}) and then went nan; training has diverged."
    if fault == "loss_spike":
        s0, l0_, g0_ = ev["first"]
        return f"Loss spiked to {_num(l0_, 3)} at step {s0} (grad norm {_num(g0_, 3)}) and then recovered; keep watching."
    if fault == "grad_explosion":
        s0, _, g0_ = ev["first"]; _, _, g1 = ev["last"]
        return f"Grad norm grew from {_num(g0_, 3)} at step {s0} to {_num(g1, 3)} at step {step} and loss is rising; it is exploding."
    if fault == "overfitting":
        lo = min(eval_hist); return f"Eval loss rose from {lo:.3f} to {eval_hist[-1]:.3f} over the last evals while train loss kept falling."
    if fault == "collapse":
        return "Completion length, entropy and reward std collapsed and samples are degenerate; the policy has collapsed."
    if fault == "reward_hacking":
        hi = max(acc_hist); return (f"Train reward rose to {rew_hist[-1]:.2f} while held-out accuracy fell from {hi:.1f} to "
                                     f"{acc_hist[-1]:.1f}; the model is gaming the reward.")
    if fault == "oom":
        gb = rng.choice([1.5, 2.0, 2.5, 4.0, 8.0, 16.0]); cap = rng.choice([23.6, 39.4, 79.2, 139.8])
        L.add("Traceback (most recent call last):", True)
        L.add('  File "/opt/train.py", line 214, in training_step', True)
        L.add("    loss = model(**batch).loss")
        L.add(f"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate {gb:.2f} GiB. GPU 0 has a total capacity of "
              f"{cap:.2f} GiB of which {rng.uniform(0.1, 1.5):.2f} GiB is free.", True)
        return f"CUDA out of memory at step {step} while allocating {gb:.2f} GiB on a {cap:.0f} GiB GPU."
    if fault == "stalled":
        if rng.random() < 0.3:
            L.add(f"[rank{rng.randint(0, 7)}]:[E ProcessGroupNCCL.cpp:616] Watchdog caught collective operation timeout: "
                  f"WorkNCCL(SeqNum={rng.randint(1000, 90000)}, OpType=ALLREDUCE) ran for 1800000 milliseconds before timing out.", True)
        else:
            L.flag.add(len(L.lines) - 1)
        return f"No new output for {{age}}; steps normally arrive every ~{_dur(sec)} and the last logged step is {step}."
    if fault == "job_terminated":
        v = rng.choice([
            ["[modal-client] Temporary failure in name resolution", "Stopping app - local client disconnected.",
             "Runner terminated."],
            ["client_loop: send disconnect: Broken pipe"],
            ["Received SIGTERM: instance is being preempted. Shutting down.", "Terminated"],
            ["srun: error: node-07: task 0: Terminated", "slurmstepd: *** JOB 48213 CANCELLED DUE TO TIME LIMIT ***"],
            ["Job was killed by the scheduler (exit code 137)."],
        ])
        for s in v:
            L.add(s, True)
        return f"The job was terminated at step {step} ({v[-1][:60].rstrip('.')}) before finishing."
    if fault == "silent_save_failure":
        v = rng.randint(0, 2)
        if v == 0:
            L.add(f"Saving model checkpoint to /work/out/checkpoint-{step}")
            L.add(f"OSError: [Errno 28] No space left on device: '/work/out/checkpoint-{step}/model.safetensors'", True)
            L.add("Exception ignored while saving; continuing training", True)
            L.add(_metrics_line("plain", step + 1, step * 2, {"loss": 0.4}, L.t, rng))
            return f"Saving checkpoint-{step} failed (disk full) but the job ignored the error and kept going."
        if v == 1:
            L.add("Training completed. Do not forget to share your model on huggingface.co/models =)")
            L.add("WARNING: no checkpoint found in /work/out; skipping upload", True)
            L.add("=== done; UPLOADED", True)
            return "Training finished but no checkpoint was ever written, so nothing was uploaded despite the 'UPLOADED' message."
        L.add(f"hf upload: 403 Forbidden: you don't have write access to this repo", True)
        L.add("upload step finished", True)
        return f"Uploading checkpoint-{step} failed with 403 Forbidden, but the script reported the upload as finished."
    raise ValueError(fault)


# ---------------------------------------------------------------------------------------
# Evaluation jobs
# ---------------------------------------------------------------------------------------

def sim_eval(rng: random.Random, fault: str) -> dict:
    start = dt.datetime(2026, rng.randint(1, 11), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59))
    L = Log(rng, start)
    for _ in range(rng.randint(4, 12)):
        L.add(_noise(rng, L.t, setup=True))
    subsets = rng.sample(["aime24", "aime25", "amc23", "hmmt_feb", "math500", "gsm8k", "livecodebench", "cipherbank", "tau2_retail"], rng.randint(1, 4))
    max_tok = rng.choice([2048, 4096, 8192, 16384, 32768])
    k = rng.choice([1, 4, 8, 16])
    seeds = rng.choice([1, 1, 3, 3, 5])
    total_items = 0
    trunc_frac = rng.uniform(0.2, 0.85) if fault == "eval_truncation" else rng.uniform(0, 0.04)
    sec = rng.uniform(1, 8)
    early_stop = fault in ("oom", "stalled", "job_terminated")
    stop_at = rng.randint(0, len(subsets) - 1) if early_stop else None
    scores = []
    for si, sub in enumerate(subsets):
        n = rng.choice([30, 40, 50, 100, 200, 500])
        total_items += n
        p = n * k
        for q in range(rng.randint(3, 12)):
            L.t += dt.timedelta(seconds=sec * rng.uniform(5, 20))
            done = int(p * (q + 1) / 12)
            L.add(f"Processed prompts: {int(100 * done / p):3d}%|{'█' * (done * 10 // p)}| {done}/{p} [00:{rng.randint(10, 59)}<00:{rng.randint(10, 59)}, {rng.uniform(1, 40):.2f}it/s]")
            if early_stop and si == stop_at and q >= 1 and rng.random() < 0.5:
                break
        if early_stop and si == stop_at:
            return _eval_end(rng, L, fault, sec, sub)
        L.noise(0.4)
        length = int(p * trunc_frac)
        if fault == "collapse":
            sc, toks = 0.0, rng.uniform(1, 4)
            for _ in range(rng.randint(2, 4)):
                L.add(f"output[{rng.randint(0, n)}]: {rng.choice(DEGENERATE)!r}", True)
        else:
            sc = rng.uniform(15, 75) * (1 - 0.8 * trunc_frac) ; toks = rng.uniform(300, max_tok * 0.5)
            if fault == "eval_truncation":
                toks = max_tok * rng.uniform(0.6, 0.95)
        scores.append(sc)
        L.add(f"[eval] {sub} avg@{k} = {sc:.1f} (n={n}, max_tokens={max_tok})", fault == "collapse")
        L.add(f"finish_reason: stop={p - length} length={length} | mean output tokens {toks:.0f}",
              fault in ("eval_truncation", "collapse"))
        if fault == "eval_truncation" and rng.random() < 0.6:
            L.add(f"WARNING: {length}/{p} outputs hit max_tokens={max_tok}", True)
        L.noise(0.4)

    mean = sum(scores) / len(scores)
    if fault == "collapse":
        return {"log": L, "age": rng.uniform(0, 30),
                "diag": f"Every sample is degenerate (outputs like {DEGENERATE[0]!r}) and the score is 0.0; the model has collapsed."}
    if fault == "eval_truncation":
        return {"log": L, "age": rng.uniform(0, 30),
                "diag": f"About {trunc_frac * 100:.0f}% of outputs stopped at max_tokens={max_tok}, so the scores are not valid."}

    base = rng.uniform(20, 70)
    if fault == "noisy_eval_win":
        if rng.random() < 0.5:
            se = rng.uniform(2.0, 4.5); bse = rng.uniform(0.6, 1.5)
            delta = rng.uniform(0.3, 1.8) * math.sqrt(se ** 2 + bse ** 2)
            L.add(f"candidate {base + delta:.1f} ± {se:.1f} | base {base:.1f} ± {bse:.1f} | delta {delta:+.1f}", True)
        else:
            delta = rng.uniform(0.8, 4.0); n_small = rng.choice([30, 40, 50])
            L.add(f"candidate {base + delta:.1f} (1 seed, n={n_small}, avg@1) | base {base:.1f} (avg@16) | delta {delta:+.1f}", True)
            se = 100 * math.sqrt(0.25 / n_small); bse = 0.0
        L.add(rng.choice(["→ NEW BEST, promoting candidate", "new best! saving as best model", "IMPROVED → launching next round from candidate"]), True)
        return {"log": L, "age": rng.uniform(0, 30),
                "diag": (f"The +{delta:.1f} gain is within the noise (±{math.sqrt(se ** 2 + bse ** 2):.1f}), "
                         "so the 'new best' is not a real improvement.")}
    # healthy summaries: real win, or small delta correctly not promoted
    se = rng.uniform(0.5, 1.5); bse = rng.uniform(0.5, 1.5)
    if rng.random() < 0.5:
        delta = rng.uniform(3.0, 5.0) * math.sqrt(se ** 2 + bse ** 2)
        L.add(f"candidate {base + delta:.1f} ± {se:.1f} | base {base:.1f} ± {bse:.1f} | delta {delta:+.1f} ({seeds} seeds)")
        L.add("→ NEW BEST, promoting candidate")
        msg = f"Candidate beats base by {delta:+.1f}, well above the noise (±{math.sqrt(se ** 2 + bse ** 2):.1f}); results look valid."
    else:
        delta = rng.uniform(-1.5, 1.5)
        L.add(f"candidate {base + delta:.1f} ± {se:.1f} | base {base:.1f} ± {bse:.1f} | delta {delta:+.1f} ({seeds} seeds)")
        L.add("→ no significant change, keeping base")
        msg = f"Delta {delta:+.1f} is within noise and the job correctly kept the base; eval completed normally."
    return {"log": L, "age": rng.uniform(0, 30), "diag": msg}


def _eval_end(rng, L: Log, fault, sec, sub) -> dict:
    if fault == "oom":
        v = rng.choice([
            "ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when initializing the engine.",
            f"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate {rng.choice([1.0, 2.0, 3.5])} GiB.",
            "RuntimeError: CUDA error: out of memory",
        ])
        L.add("Traceback (most recent call last):", True)
        L.add(v, True)
        return {"log": L, "age": rng.uniform(0, 60), "diag": f"The eval ran out of GPU memory during {sub}: {v[:70]}."}
    if fault == "stalled":
        L.flag.add(len(L.lines) - 1)
        age = rng.uniform(15 * 60, 3 * 3600)
        return {"log": L, "age": age,
                "diag": f"No output for {_dur(age)} during {sub}; progress lines normally arrive every ~{_dur(sec * 12)}."}
    v = rng.choice([["Stopping app - local client disconnected.", "Runner terminated."],
                    ["Received SIGTERM: instance is being preempted. Shutting down."],
                    ["Job was killed by the scheduler (exit code 137)."]])
    for s in v:
        L.add(s, True)
    return {"log": L, "age": rng.uniform(0, 60), "diag": f"The eval job was terminated during {sub} ({v[0][:50].rstrip('.')})."}


# ---------------------------------------------------------------------------------------

def make_example(rng: random.Random, fault: str, job: str, fmt: str) -> dict:
    out = sim_eval(rng, fault) if job == "eval" else sim_train(rng, job, fmt, fault)
    L: Log = out["log"]
    tail = L.lines[-rng.randint(120, 260):]
    off = len(L.lines) - len(tail)
    lines = digest(tail)
    flagged = {i - off for i in L.flag if i >= off}
    ev = evidence_lines(lines, flagged)
    if fault != "healthy" and not ev:
        return {}
    name = rng.choice([f"{job}-run-{rng.randint(1, 40)}", f"{job}-{rng.choice(WORDS)}", f"job-{rng.randrange(16**4):04x}",
                       f"{rng.choice(['ministral', 'qwen', 'llama', 'gemma'])}-{job}-r{rng.randint(1, 6)}"])
    header = f"job: {name} | now: {L.t + dt.timedelta(seconds=out['age']):%H:%M:%S} | last line: {_dur(out['age'])} ago"
    return {"window": render(lines, header), "fault": fault, "evidence": [] if fault == "healthy" else ev,
            "diagnosis": out["diag"], "job": job, "fmt": fmt if job != "eval" else "eval"}
