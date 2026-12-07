"""Score the doctor's LIVE predictions on the injection runs against the measured outcomes.

Writes outcome.json into each run's rundoc record (label + failure step from the measured events),
then uses rundoc's own scoring (records.score_run): warned before the failure? lead time? false alarms?
'degraded' runs (worse than their twins, no named event) are left out: no single-run doctor can know.

  python scripts/score_live.py --sweep data/inject/pilot3
"""
import argparse
import collections as C
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", default="data/inject/pilot3")
a = ap.parse_args()
d = Path(a.sweep)
os.environ["RUNDOC_HOME"] = str(d / "rundoc_home")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rundoc.records import _checks, _interventions, score_run  # noqa: E402
from rundoc.watch import RUNS_DIR  # noqa: E402

labels = {x["name"]: x for x in json.load(open(d.parent / f"{d.name}_labels.json"))["runs"]}
agg = C.defaultdict(list)
for rd in sorted(RUNS_DIR.glob("*")):
    lab = labels.get(rd.name)
    if not lab or lab["label"] in ("degraded", "oom"):
        continue
    ev = lab["events"]
    at = ev.get(lab["label"]) if lab["label"] != "healthy" else None
    o = {"label": lab["label"], "at_step": at, "end_step": lab["steps"], "censored": False,
         "note": f"measured vs clean twins (z={lab['z']})"}
    (rd / "outcome.json").write_text(json.dumps(o, indent=1))
    r = score_run(_checks(rd.name), o, _interventions(rd.name))
    agg[lab["label"]].append(r)
    print(f"{rd.name:32s} {json.dumps(r)}")
print()
for k, rs in sorted(agg.items()):
    if k == "healthy":
        fa = sum(r["false_alarms"] for r in rs); n = sum(r["healthy_checks"] for r in rs)
        print(f"healthy runs {len(rs)}: false alarms {fa}/{n} checks ({fa / max(n, 1):.0%}), runs with any alarm {sum(r['false_alarms'] > 0 for r in rs)}/{len(rs)}")
    else:
        wb = [r for r in rs if r.get("warned_before")]
        leads = [r["lead_steps"] for r in wb if r.get("lead_steps") is not None]
        print(f"{k} runs {len(rs)}: warned before {len(wb)}/{len(rs)}, caught after {sum(r.get('caught_after', False) for r in rs)}/{len(rs)}, "
              f"lead steps {sorted(leads)}")
