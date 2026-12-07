"""Triage GitHub incident candidates with the teacher model. Output is a PROPOSAL for a human to
confirm; nothing here enters the D5 test set until it has been checked by hand.

  python scripts/triage_issues.py --in data/issues/all.jsonl --out data/issues/triage.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rundoc import backends  # noqa: E402
from rundoc.prompt import FAULTS  # noqa: E402

ASK = """You are labelling real ML training incidents from a GitHub issue for a test set.
Fault labels: {labels}.

Read the issue and its comments. Answer with one JSON object only:
{{"training_dynamics": true|false,   // is the pasted log a training run whose metrics show the problem?
  "label": <one fault label, or "healthy" if the reporter's run was actually fine, or null if unclear>,
  "accept": [<other labels that also fit>],
  "cause": <one sentence: the root cause as established in the thread, or "unknown">,
  "cause_source": "maintainer"|"reporter"|"none",   // who established the cause
  "log_start": <first line of the pasted training log, copied exactly>,
  "confidence": "high"|"medium"|"low"}}

Issue: {title}
URL: {url}
--- body ---
{body}
--- comments ---
{comments}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/issues/all.jsonl")
    ap.add_argument("--out", default="data/issues/triage.jsonl")
    ap.add_argument("--backend", default="meta")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    be = backends.make(a.backend, a.model)

    def one(r):
        cm = "\n\n".join(f"[{c['by']} ({c['assoc']})]: {c['body'][:2500]}" for c in r["comments"][:15])
        q = ASK.format(labels=", ".join(FAULTS), title=r["title"], url=r["url"], body=r["body"][:12000], comments=cm[:12000])
        try:
            raw = be.chat(q, max_tokens=800, timeout=240)
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)}
        s, e = raw.find("{"), raw.rfind("}")
        try:
            return json.loads(raw[s:e + 1])
        except Exception:  # noqa: BLE001
            return {"error": "unparseable", "raw": raw[:500]}

    with cf.ThreadPoolExecutor(12) as ex:
        res = list(ex.map(one, rows))
    with open(a.out, "w") as f:
        for r, t in zip(rows, res):
            f.write(json.dumps({"url": r["url"], "title": r["title"], "repo": r["repo"], "triage": t, "checked_by_human": False}) + "\n")
    good = [t for t in res if t.get("training_dynamics") and t.get("label") and t.get("confidence") in ("high", "medium")]
    import collections as C
    print(f"{len(res)} triaged; {len(good)} usable proposals; labels {C.Counter(t['label'] for t in good)}; "
          f"cause from maintainer {sum(t.get('cause_source') == 'maintainer' for t in good)}; tokens in {be.usage_in} out {be.usage_out}")


if __name__ == "__main__":
    main()
