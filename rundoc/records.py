"""Close the loop: a run's real outcome turns its recorded checks into labelled training data.

  rundoc outcome sft2 healthy --note "finished, eval 0.98 F1"
  rundoc outcome gdpo5 grad_explosion --from-check 7 --note "eval fell 45.9 -> 26.9"
  rundoc export out.jsonl            # every labelled window, in the training format
  rundoc runs                        # list runs with check counts and outcomes

Labelling rule: checks before --from-check are labelled healthy, checks from it on get the fault.
Without --from-check the whole run gets the outcome label (right for healthy runs).
"""
from __future__ import annotations

import argparse
import json

from .prompt import ACTIONS, FAULTS, SYSTEM, user_message
from .watch import RUNS_DIR


def _checks(run: str) -> list[dict]:
    p = RUNS_DIR / run / "checks.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def outcome(argv):
    ap = argparse.ArgumentParser(prog="rundoc outcome")
    ap.add_argument("run")
    ap.add_argument("label", choices=list(FAULTS))
    ap.add_argument("--from-check", type=int, default=0, help="first check index (0-based) where the fault was present")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    d = RUNS_DIR / a.run
    if not d.exists():
        raise SystemExit(f"no run {a.run!r} in {RUNS_DIR}")
    (d / "outcome.json").write_text(json.dumps({"label": a.label, "from_check": a.from_check, "note": a.note}, indent=1))
    n = len(_checks(a.run))
    print(f"[rundoc] {a.run}: outcome {a.label} from check {a.from_check} ({n} checks recorded)")


def export(argv):
    ap = argparse.ArgumentParser(prog="rundoc export")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    rows = 0
    with open(a.out, "w") as f:
        for d in sorted(RUNS_DIR.glob("*")):
            oc = d / "outcome.json"
            if not oc.exists():
                continue
            o = json.loads(oc.read_text())
            for i, c in enumerate(_checks(d.name)):
                label = o["label"] if i >= o["from_check"] else "healthy"
                f.write(json.dumps({
                    "messages": [{"role": "user", "content": SYSTEM + "\n\n" + user_message(c["window"])}],
                    "meta": {"fault": label, "run": d.name, "check": i, "doctor_said": (c["verdict"] or {}).get("fault"),
                             "doctor": f"{c['backend']}:{c['model']}", "action": ACTIONS[label], "source": "recorded"},
                }) + "\n")
                rows += 1
    print(f"[rundoc] exported {rows} labelled windows -> {a.out}")


def runs(argv):
    for d in sorted(RUNS_DIR.glob("*")):
        cs = _checks(d.name)
        faults = sum(1 for c in cs if c["verdict"] and c["verdict"]["fault"] != "healthy")
        oc = d / "outcome.json"
        o = json.loads(oc.read_text())["label"] if oc.exists() else "-"
        print(f"{d.name:28s} checks {len(cs):4d}  flagged {faults:3d}  outcome {o}")
