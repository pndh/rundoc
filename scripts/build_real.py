"""Set C: windows cut from our own real job logs (Dec 2026 OPSE/GDPO/τ²/cipher runs).

Each item: a raw log, where to cut it, the acceptable labels (some real incidents fit two
labels), and a regex marking the evidence lines. Labels come from what we later learned
about each run (eval scores, post-mortems), not from the log alone.
Handles and job ids are scrubbed before anything is written.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rundoc.digest import digest, evidence_lines, render  # noqa: E402
from rundoc.prompt import SYSTEM, user_message  # noqa: E402

RAW = ROOT / "data" / "real_raw"
RUNS = Path.home() / "opse-runpod" / "runs"

# (id, file, cut, labels, evidence regex, last-line age, note)
#   cut: None = whole file; ("before", regex) = stop before first match; ("nth", regex, n) = stop after nth match
ITEMS = [
    ("gdpo2a-train-late", RAW / "gdpo2a_r1_train.log", None, ["grad_explosion", "collapse"], r"'grad_norm': '(0\.[4-9]|[1-9])", "6 s",
     "offline GRPO, lr 2e-5 x 2 epochs: grad norm 0.08 -> 2.2; model later scored 26.9 vs 45.9"),
    ("gdpo2a-train-early", RAW / "gdpo2a_r1_train.log", ("nth", r"'grad_norm'", 12), ["healthy"], None, "9 s",
     "same run before the grad norm took off"),
    ("gdpo2a-job", RAW / "gdpo2a_job.log", None, ["grad_explosion", "collapse"], r"grad_norm_last|avg@4", "4 s",
     "round summary shows grad norm 0.08 -> 1.94, quick eval 26.9"),
    ("gdpo4-job", RAW / "gdpo4_job.log", None, ["reward_hacking"], r"\[health r[34]\]|avg@4", "3 s",
     "self-graded health improves every round, real accuracy 45.9 -> 34.1; baseline score is not in the log"),
    ("gdpo3s8-job", RAW / "gdpo3s8_job.log", None, ["healthy"], None, "2 s", "clean avg@16 eval, 45.9"),
    ("gdpo1-train-r1", RUNS / "dumps/runs/gdpo1/r1_train.log", None, ["healthy"], None, "5 s", "healthy GRPO round"),
    ("gdpo1-train-r2", RUNS / "dumps/runs/gdpo1/r2_train.log", None, ["healthy"], None, "7 s", "healthy GRPO round"),
    ("gdpo2a-eval-shutdown", RAW / "gdpo2a_evals_r1_quick.log", ("before", r"^Traceback"), ["healthy"], None, "1 s",
     "normal vLLM shutdown (SIGTERM to its own engine) after a finished eval"),
    ("cipher-sft4-client", RUNS / "modal_cipher_sft4.log", None, ["job_terminated"], r"name resolution", "2 s",
     "local network drop killed the Modal client and the app"),
    ("cipher-sft1-nosave", RUNS / "modal_cipher_sft1.log", None, ["silent_save_failure"], r"Unrecognized model|ValidationError", "3 s",
     "save_strategy was 'no': no adapter written, merge then failed"),
    ("cipher-base-eval", RUNS / "modal_cipher_base.log", None, ["healthy"], None, "4 s", "finished eval job"),
    ("tau2-b-done", RUNS / "modal_tau2v3_b.log", None, ["healthy"], None, "3 s", "finished τ² job"),
    ("tau2-dead-client", RUNS / "modal_tau2v3.log", None, ["stalled", "job_terminated"], r"tau2 run base telecom", "41 min",
     "tool timeout killed the detached client; the log just stops"),
    ("tau2-retail-run", RUNS / "t2/runs/tau2v3/tau2_base_retail.log", None, ["healthy"], None, "12 s", "τ² retail domain mid-run"),
    ("cipher-sft3-train", RUNS / "cs3/runs/cipher_sft3/sft.log", None, ["healthy"], None, "5 s", "healthy SFT"),
    ("circuit1-check", RUNS / "modal_circuit1.log", None, ["healthy"], None, "2 s", "finished circuit check"),
]

SCRUB = [(r"huynp2|pndhpndh", "user"), (r"ap-[A-Za-z0-9]{16,}", "ap-XXXX"), (r"fc-[A-Za-z0-9]{16,}", "fc-XXXX"),
         (r"j-user-[0-9a-f]+-[\w-]+", "job-node")]


def scrub(s: str) -> str:
    for a, b in SCRUB:
        s = re.sub(a, b, s)
    return s


def main():
    rows = []
    for iid, path, cut, labels, ev_re, age, note in ITEMS:
        if not path.exists():
            print(f"[skip] {iid}: missing {path}"); continue
        lines = [scrub(l) for l in path.read_text(errors="ignore").split("\n")]
        if cut and cut[0] == "before":
            k = next(i for i, l in enumerate(lines) if re.search(cut[1], l)); lines = lines[:k]
        elif cut and cut[0] == "nth":
            hits = [i for i, l in enumerate(lines) if re.search(cut[1], l)]; lines = lines[: hits[cut[2] - 1] + 1]
        tail = lines[-260:]
        win = digest(tail)
        flagged = {i for i, l in enumerate(tail) if ev_re and re.search(ev_re, l)}
        ev = evidence_lines(win, flagged)
        header = f"job: {iid.rsplit('-', 1)[0]} | now: 23:59:00 | last line: {age} ago"
        rows.append({"messages": [{"role": "user", "content": SYSTEM + "\n\n" + user_message(render(win, header))}],
                     "meta": {"fault": labels[0], "accept": labels, "evidence": ev, "id": iid, "note": note,
                              "job": "real", "fmt": "real"}})
        print(f"[C] {iid:22s} {labels} lines={len(win)} evidence={ev[:6]}")
    with open(ROOT / "data" / "test_C.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[C] wrote {len(rows)} items")


if __name__ == "__main__":
    main()
