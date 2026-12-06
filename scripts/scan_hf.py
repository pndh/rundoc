"""Find public HF model repos that ship training logs (trainer_state.json), record metadata for
sweep grouping, and download the most complete log per repo.

  python scripts/scan_hf.py --limit 300000 --out data/hf_raw
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def step_of(f: str) -> int:
    m = re.search(r"checkpoint-(\d+)/", f)
    return int(m.group(1)) if m else 10**12  # root file = final state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300000)
    ap.add_argument("--out", default="data/hf_raw")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out); (out / "states").mkdir(parents=True, exist_ok=True)
    api = HfApi()
    index = out / "index.jsonl"
    seen = 0; hits = []; t0 = time.time()
    with open(index, "w") as f:
        for m in api.list_models(sort="lastModified", limit=a.limit, expand=["siblings", "createdAt", "lastModified", "cardData", "pipeline_tag", "library_name"]):
            seen += 1
            files = [s.rfilename for s in (m.siblings or [])]
            ts = [x for x in files if x.endswith("trainer_state.json")]
            if not ts:
                continue
            card = m.card_data.to_dict() if getattr(m, "card_data", None) else {}
            rec = {"id": m.id, "author": m.id.split("/")[0], "file": max(ts, key=step_of), "n_ckpt_states": len(ts),
                   "created": str(m.created_at)[:19], "modified": str(m.last_modified)[:19],
                   "base_model": card.get("base_model"), "datasets": card.get("datasets"), "tags": (card.get("tags") or [])[:20],
                   "pipeline": getattr(m, "pipeline_tag", None), "library": getattr(m, "library_name", None),
                   "has_tfevents": any("tfevents" in x for x in files)}
            hits.append(rec); f.write(json.dumps(rec) + "\n")
            if seen % 20000 == 0:
                print(f"[scan] seen {seen} hits {len(hits)} {time.time() - t0:.0f}s", flush=True)
    print(f"[scan] done: seen {seen}, repos with trainer_state {len(hits)}", flush=True)

    def get(rec):
        dst = out / "states" / (rec["id"].replace("/", "__") + ".json")
        if dst.exists():
            return 1
        try:
            p = hf_hub_download(rec["id"], rec["file"])
            dst.write_text(Path(p).read_text())
            return 1
        except Exception:  # noqa: BLE001  gated/deleted repos
            return 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        ok = 0
        for i, r in enumerate(ex.map(get, hits), 1):
            ok += r
            if i % 1000 == 0:
                print(f"[fetch] {i}/{len(hits)} ok {ok}", flush=True)
    print(f"[fetch] done: {ok}/{len(hits)} downloaded to {out / 'states'}", flush=True)


if __name__ == "__main__":
    main()
