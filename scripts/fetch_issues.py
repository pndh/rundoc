"""Collect real training incidents from GitHub issues: people paste their logs, maintainers reply
with the cause. These are candidates for D5 (real failures, test only). Each one still needs a
human check before it enters the test set.

  python scripts/fetch_issues.py --out data/issues/candidates.jsonl

Uses the gh CLI (search API, ~30 requests/min). Keeps issues whose body holds at least 5 lines
with training metrics, plus the comment thread so the cause can be read off it.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

REPOS_MORE = ["huggingface/peft", "pytorch/torchtune", "NVIDIA/NeMo", "modelscope/ms-swift", "allenai/open-instruct",
              "EleutherAI/gpt-neox", "karpathy/nanoGPT", "microsoft/DeepSpeed", "Lightning-AI/litgpt", "OpenAccess-AI-Collective/axolotl"]
QUERIES_MORE = ['"grad_norm" "learning_rate" "epoch"', '"train_loss" nan', '"loss" "suddenly"', '"loss" "jumps"',
                '"eval_loss" "overfit"', '"loss" "increase" training', '"kl" "reward" grpo']
REPOS = ["huggingface/trl", "huggingface/transformers", "axolotl-ai-cloud/axolotl", "unslothai/unsloth",
         "volcengine/verl", "OpenRLHF/OpenRLHF", "hiyouga/LLaMA-Factory", "huggingface/accelerate"]
QUERIES = ['"loss" nan', '"grad_norm" explod', '"loss" spike', '"eval_loss" increasing', '"loss" diverg',
           '"grad_norm" inf', '"reward" collapse', '"loss is nan"', '"loss" "not decreasing"', 'overfitting "eval_loss"']
METRIC = re.compile(r"""(['"]?(loss|grad_norm|eval_loss|learning_rate|reward)['"]?\s*[:=]\s*['"]?[-\d.]+(e[-+]?\d+)?|nan)""", re.I)


def gh(*args) -> dict | list:
    for attempt in range(4):
        r = subprocess.run(["gh", "api", *args], capture_output=True, text=True)
        if r.returncode == 0:
            return json.loads(r.stdout)
        if "rate limit" in r.stderr.lower():
            time.sleep(30 * (attempt + 1))
            continue
        raise RuntimeError(r.stderr[:300])
    raise RuntimeError("rate limited")


def metric_lines(text: str) -> list[str]:
    return [l for l in (text or "").splitlines() if len(METRIC.findall(l)) >= 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/issues/candidates.jsonl")
    ap.add_argument("--per-query", type=int, default=30)
    ap.add_argument("--more", action="store_true", help="second pass: more repos and broader queries")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen, kept = set(), 0
    with open(out, "w") as f:
        for repo in (REPOS + REPOS_MORE if a.more else REPOS):
            for q in (QUERIES_MORE + (QUERIES if repo in REPOS_MORE else []) if a.more else QUERIES):
                try:
                    res = gh("-X", "GET", "search/issues", "-f", f"q={q} repo:{repo} is:issue",
                             "-f", f"per_page={a.per_query}")
                except RuntimeError as e:
                    print(f"[skip] {repo} {q}: {e}")
                    continue
                time.sleep(2.2)
                for it in res.get("items", []):
                    if it["html_url"] in seen:
                        continue
                    seen.add(it["html_url"])
                    ml = metric_lines(it.get("body"))
                    if len(ml) < 5:
                        continue
                    comments = []
                    if it.get("comments"):
                        try:
                            cs = gh(it["comments_url"].replace("https://api.github.com/", "") + "?per_page=30")
                            comments = [{"by": c["user"]["login"], "assoc": c.get("author_association"),
                                         "body": c["body"][:3000]} for c in cs]
                        except RuntimeError:
                            pass
                    f.write(json.dumps({"url": it["html_url"], "repo": repo, "title": it["title"], "state": it["state"],
                                        "created": it["created_at"][:10], "query": q, "n_metric_lines": len(ml),
                                        "body": it["body"][:20000], "comments": comments}) + "\n")
                    kept += 1
            print(f"[{repo}] kept so far {kept}", flush=True)
    print(f"done: {kept} candidates from {len(seen)} issues -> {out}")


if __name__ == "__main__":
    main()
