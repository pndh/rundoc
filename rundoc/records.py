"""Close the loop: a run's real outcome turns its recorded checks into labelled training data.

Every check is stored with the step it was made at, before the outcome is known. Later:

  rundoc outcome sft2 healthy --end-step 4000 --note "finished, eval improved"
  rundoc outcome gdpo5 grad_explosion --at-step 620 --note "eval fell 45.9 -> 26.9"
  rundoc outcome sft3 healthy --end-step 900 --censored --note "killed by me for an unrelated reason"
  rundoc intervene gdpo5 "lr 3e-4 -> 1e-4" --at-step 400
  rundoc export out.jsonl            # every labelled window, in the training format
  rundoc score                       # forecast hits, false alarms and lead time per run
  rundoc runs

Labelling rules
  * fault now: checks at or after the failure step (--at-step) get the fault; earlier checks are healthy.
    Without a step, --from-check N works the same way by check index (old records).
  * forecast target: a check before the failure step targets {fault, horizon = at_step - step}.
  * intervention: checks after an intervention are marked intervened. If you changed the run because
    of a warning and the failure never came, that warning is not counted wrong; it is set aside.
  * censored: a run that ended before its outcome was known (--censored) gives no forecast targets
    whose horizon reaches past its end; we do not call it healthy.
"""
from __future__ import annotations

import argparse
import json

from .prompt import ACTIONS, FAULTS, SYSTEM, forecast_of, user_message
from . import watch


def _root():
    return watch.RUNS_DIR  # looked up at call time (RUNDOC_HOME, tests)


def _checks(run: str) -> list[dict]:
    p = _root() / run / "checks.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def _interventions(run: str) -> list[dict]:
    p = _root() / run / "interventions.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def _run_dir(run: str):
    d = _root() / run
    if not d.exists():
        raise SystemExit(f"no run {run!r} in {_root()}")
    return d


def outcome(argv):
    ap = argparse.ArgumentParser(prog="rundoc outcome")
    ap.add_argument("run")
    ap.add_argument("label", choices=list(FAULTS))
    ap.add_argument("--at-step", type=int, default=None, help="training step where the fault became real")
    ap.add_argument("--from-check", type=int, default=None, help="older form: first check index (0-based) with the fault")
    ap.add_argument("--end-step", type=int, default=None, help="last step the run reached")
    ap.add_argument("--censored", action="store_true", help="run ended before its outcome was known")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    d = _run_dir(a.run)
    o = {"label": a.label, "at_step": a.at_step, "from_check": a.from_check, "end_step": a.end_step,
         "censored": a.censored, "note": a.note}
    (d / "outcome.json").write_text(json.dumps(o, indent=1))
    print(f"[rundoc] {a.run}: outcome {a.label}" + (f" at step {a.at_step}" if a.at_step is not None else "")
          + (" (censored)" if a.censored else "") + f", {len(_checks(a.run))} checks recorded")


def intervene(argv):
    ap = argparse.ArgumentParser(prog="rundoc intervene")
    ap.add_argument("run")
    ap.add_argument("what", help='what you changed, e.g. "lr 3e-4 -> 1e-4"')
    ap.add_argument("--at-step", type=int, default=None)
    a = ap.parse_args(argv)
    d = _run_dir(a.run)
    import datetime as dt
    with open(d / "interventions.jsonl", "a") as f:
        f.write(json.dumps({"t": dt.datetime.now().isoformat(timespec="seconds"), "step": a.at_step, "what": a.what}) + "\n")
    print(f"[rundoc] {a.run}: intervention recorded ({a.what})")


def label_checks(checks: list[dict], o: dict, interventions: list[dict]) -> list[dict]:
    """Per check: the fault present now, the forecast target, and whether it is usable for each."""
    out = []
    at, end = o.get("at_step"), o.get("end_step")
    i_steps = [x["step"] for x in interventions if x.get("step") is not None]
    first_iv = min(i_steps) if i_steps else None
    for i, c in enumerate(checks):
        s = c.get("step")
        if at is not None and s is not None:
            present = s >= at
        elif o.get("from_check") is not None:
            present = i >= o["from_check"]
        else:
            present = o["label"] != "healthy"  # whole-run label
        now = o["label"] if present else "healthy"
        target = None
        if o["label"] != "healthy" and not present and at is not None and s is not None:
            target = {"fault": o["label"], "horizon_steps": at - s}
        elif o["label"] == "healthy" and not o.get("censored"):
            target = {"fault": "healthy", "horizon_steps": (end - s) if (end and s is not None) else None}
        intervened = first_iv is not None and s is not None and s >= first_iv
        out.append({"now": now, "target": target, "intervened": intervened})
    return out


def export(argv):
    ap = argparse.ArgumentParser(prog="rundoc export")
    ap.add_argument("out")
    ap.add_argument("--keep-intervened", action="store_true")
    a = ap.parse_args(argv)
    rows = skipped = 0
    with open(a.out, "w") as f:
        for d in sorted(_root().glob("*")):
            oc = d / "outcome.json"
            if not oc.exists():
                continue
            o = json.loads(oc.read_text())
            cs = _checks(d.name)
            for i, (c, lab) in enumerate(zip(cs, label_checks(cs, o, _interventions(d.name)))):
                if lab["intervened"] and not a.keep_intervened:
                    skipped += 1
                    continue
                f.write(json.dumps({
                    "messages": [{"role": "user", "content": SYSTEM + "\n\n" + user_message(c["window"])}],
                    "meta": {"fault": lab["now"], "forecast_target": lab["target"], "intervened": lab["intervened"],
                             "run": d.name, "check": i, "step": c.get("step"),
                             "doctor_said": (c["verdict"] or {}).get("fault"), "doctor_forecast": forecast_of(c["verdict"]),
                             "doctor": f"{c['backend']}:{c['model']}", "action": ACTIONS[lab["now"]], "source": "recorded"},
                }) + "\n")
                rows += 1
    print(f"[rundoc] exported {rows} labelled windows -> {a.out}" + (f" ({skipped} after interventions set aside)" if skipped else ""))


def score_run(checks: list[dict], o: dict, interventions: list[dict]) -> dict:
    """Did the doctor warn before the failure, how early, and did it cry wolf on healthy stretches."""
    labs = label_checks(checks, o, interventions)
    warn = lambda c: ((c["verdict"] or {}).get("fault", "healthy") != "healthy"
                      or ((forecast_of(c["verdict"]) or {}).get("fault", "healthy") != "healthy"
                          and forecast_of(c["verdict"])["probability"] >= 0.5))
    healthy_checks = [c for c, l in zip(checks, labs) if l["now"] == "healthy" and not l["intervened"]
                      and (o["label"] == "healthy" and not o.get("censored"))]
    res = {"label": o["label"], "checks": len(checks),
           "false_alarms": sum(warn(c) for c in healthy_checks), "healthy_checks": len(healthy_checks)}
    if o["label"] != "healthy":
        pre = [(c, l) for c, l in zip(checks, labs) if l["target"] and not l["intervened"]]
        first = next((c for c, l in pre if warn(c)), None)
        res["warned_before"] = first is not None
        res["lead_steps"] = (o["at_step"] - first["step"]) if first and o.get("at_step") is not None and first.get("step") is not None else None
        res["caught_after"] = any(warn(c) for c, l in zip(checks, labs) if l["now"] != "healthy")
    return res


def score(argv):
    for d in sorted(_root().glob("*")):
        oc = d / "outcome.json"
        if oc.exists():
            print(f"{d.name:28s} {json.dumps(score_run(_checks(d.name), json.loads(oc.read_text()), _interventions(d.name)))}")


def runs(argv):
    for d in sorted(_root().glob("*")):
        cs = _checks(d.name)
        faults = sum(1 for c in cs if c["verdict"] and c["verdict"]["fault"] != "healthy")
        oc = d / "outcome.json"
        o = json.loads(oc.read_text())["label"] if oc.exists() else "-"
        iv = len(_interventions(d.name))
        print(f"{d.name:28s} checks {len(cs):4d}  flagged {faults:3d}  interventions {iv}  outcome {o}")


def stop(argv):
    """Manual stop: the run's RundocCallback saves a checkpoint and stops at its next step."""
    ap = argparse.ArgumentParser(prog="rundoc stop")
    ap.add_argument("run")
    ap.add_argument("--why", default="manual")
    a = ap.parse_args(argv)
    import datetime as dt
    d = _run_dir(a.run)
    t = dt.datetime.now().isoformat(timespec="seconds")
    (d / "STOP").write_text(json.dumps({"t": t, "fault": None, "diagnosis": a.why, "by": "manual"}))
    with open(d / "interventions.jsonl", "a") as f:
        f.write(json.dumps({"t": t, "step": None, "what": f"manual stop: {a.why}", "auto": False}) + "\n")
    print(f"[rundoc] {a.run}: STOP written; the trainer saves a checkpoint and stops at its next step")
