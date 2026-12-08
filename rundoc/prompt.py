"""Labels, actions and the prompt shared by training, eval and the live watcher."""
from __future__ import annotations

import json

FAULTS = {
    "healthy": "nothing wrong",
    "divergence_nan": "loss or grad norm became nan/inf",
    "loss_spike": "a short loss/grad spike that recovered",
    "grad_explosion": "grad norm growing fast step after step, loss starting to rise",
    "loss_divergence": "loss jumped well above its earlier best and stayed up (learning rate too high), no nan",
    "overfitting": "train loss falling while eval loss rises over several evals",
    "collapse": "degenerate outputs: entropy/length/reward variance collapse, repeated text",
    "reward_hacking": "training reward rising while held-out accuracy falls",
    "noisy_eval_win": "a claimed improvement smaller than its measurement noise",
    "oom": "out of GPU memory",
    "stalled": "no progress for far longer than the normal step interval",
    "plateau": "the held-out task score's recent evals are not clearly better than the ones before, "
               "while training goes on: further steps may add little",
    "job_terminated": "job or client killed, disconnected or preempted mid-run",
    "silent_save_failure": "checkpoint/upload failed or never happened but the job carried on",
    "eval_truncation": "many eval outputs cut off at the token limit",
}

ACTIONS = {
    "healthy": "none",
    "divergence_nan": "stop_and_lower_lr",
    "loss_spike": "watch",
    "grad_explosion": "stop_and_lower_lr",
    "loss_divergence": "stop_and_lower_lr",
    "overfitting": "stop_use_best_checkpoint",
    "collapse": "stop_and_revert",
    "reward_hacking": "stop_and_revert",
    "noisy_eval_win": "rerun_with_more_seeds",
    "oom": "reduce_batch_or_length",
    "stalled": "inspect_or_restart",
    "plateau": "consider_stopping",  # a cost call, not a failure: never counts toward auto-stop
    "job_terminated": "relaunch_detached_and_resume",
    "silent_save_failure": "fix_saving_and_rerun",
    "eval_truncation": "raise_max_tokens",
}

SYSTEM = (
    "You watch ML training and evaluation jobs. Read the log window and decide if the job is healthy.\n"
    "Fault labels: " + ", ".join(FAULTS) + ".\n"
    "Reply with one JSON object only: "
    '{"status": "ok"|"fault", "fault": <label>, "evidence": [line numbers], '
    '"diagnosis": <one sentence with the key numbers>, "action": <action>, '
    '"forecast": {"fault": <label you expect next, or healthy>, "probability": <0-1>, "horizon_steps": <int>}}.\n'
    "fault is what is wrong now. forecast is what you expect to happen within horizon_steps if nothing changes.\n"
    "Actions: " + ", ".join(sorted(set(ACTIONS.values()))) + "."
)


def user_message(window: str) -> str:
    return f"Log window:\n{window}"


def answer(fault: str, evidence: list[int], diagnosis: str, forecast: dict | None = None) -> str:
    d = {
        "status": "ok" if fault == "healthy" else "fault",
        "fault": fault,
        "evidence": evidence[-8:],
        "diagnosis": diagnosis,
        "action": ACTIONS[fault],
    }
    if forecast:
        d["forecast"] = forecast
    return json.dumps(d)


def forecast_of(v: dict | None) -> dict | None:
    """The verdict's forecast, cleaned: label in FAULTS, probability in [0, 1], horizon > 0. None if absent or bad."""
    f = (v or {}).get("forecast")
    if not isinstance(f, dict) or f.get("fault") not in FAULTS:
        return None
    try:
        p = min(1.0, max(0.0, float(f.get("probability", 0))))
        h = int(f.get("horizon_steps") or 0)
    except (TypeError, ValueError):
        return None
    return {"fault": f["fault"], "probability": p, "horizon_steps": h} if h > 0 else None


def parse(text: str) -> dict | None:
    """Pull the JSON object out of a model reply; None if unusable."""
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        d = json.loads(text[s : e + 1])
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) and d.get("fault") in FAULTS else None
