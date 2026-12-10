"""Side by side: two eval runs from the HF results repo (mean over seeds, ± std).

  python scripts/compare_evals.py base_v03eval rd_v03
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = "pndhpndh/opse-v2"
OUT = Path(__file__).resolve().parent.parent / "eval_out" / "hf"
METRICS = ("label_acc", "false_alarm", "detect_f1", "forecast_recall", "forecast_precision", "forecast_false_alarm", "valid_json")


def summary(run: str) -> dict:
    subprocess.run(["hf", "download", REPO, "--repo-type", "dataset", "--include", f"runs/{run}/eval/summary.json",
                    "--local-dir", str(OUT)], capture_output=True)
    p = OUT / "runs" / run / "eval" / "summary.json"
    if not p.exists():
        sys.exit(f"no results for {run} yet ({REPO}: runs/{run}/eval/summary.json)")
    return json.loads(p.read_text())


def main():
    runs = sys.argv[1:] or ["base_v03eval", "rd_v03"]
    data = {r: summary(r) for r in runs}
    sets = [s for s in data[runs[0]] if all(s in d for d in data.values())]
    for s in sets:
        print(f"\n{s}")
        print(f"  {'metric':22s}" + "".join(f"{r:>20s}" for r in runs))
        for m in METRICS:
            cells = []
            for r in runs:
                v = data[r][s]["mean_std"].get(m)
                cells.append(f"{v[0]:.3f} ± {v[1]:.3f}" if v else "-")
            print(f"  {m:22s}" + "".join(f"{c:>20s}" for c in cells))
    print("\nlower is better for false_alarm and forecast_false_alarm; higher for the rest")


if __name__ == "__main__":
    main()
