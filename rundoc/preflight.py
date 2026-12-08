"""rundoc preflight: review a training job before it spends any GPU time.

  rundoc preflight train_modal.py::sft --goal "shorter code, same pass@1, works on HumanEval prompts"
  rundoc preflight train_modal.py::sft --data sample.jsonl --no-llm

Two passes:
  1. rules: things that are plainly checkable in the script (no checkpoints, no eval during training,
     a Modal GPU function without a timeout, checkpoints written to a container's /tmp) and, with
     --data, the training set itself (size, duplicates, how many prompt formats it really has).
  2. the doctor: reads the script, the goal and the rule findings, and answers the question the
     rules can't: will this run's eval tell you whether the goal was met?

The result is saved to ~/.rundoc/runs/<run>/preflight.json.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import re
from pathlib import Path

from . import backends

CONFIG_CALL = re.compile(r"(Arguments|Config)$")  # TrainingArguments, SFTConfig, GRPOConfig, DPOConfig ...
TRAINER_KEYS = {"output_dir", "learning_rate", "num_train_epochs", "max_steps", "per_device_train_batch_size"}
TEXT_KEYS = ("prompt", "user", "question", "instruction", "input", "problem", "text")

REVIEW = """You review an ML training job BEFORE it runs, so that a wasted GPU run is caught for free.
You get the goal of the run, the training script, and findings from simple checks.

Judge, concretely and only from what you are shown:
- Does the evaluation that runs during or after training actually measure the goal? (For example an
  eval split taken from the training distribution cannot show transfer to other prompt formats.)
- Is the data likely to teach what the goal needs (size, diversity, filtering, leakage into eval)?
- Method risks: epochs, learning rate, LoRA rank, checkpointing, decoding settings at eval.
Do not invent problems the script rules out. Skip generic advice. Do not repeat the rule findings: add only what they miss.

Answer with JSON only:
{"verdict": "go" | "fix_first" | "rethink",
 "eval_measures_goal": true | false,
 "issues": [{"severity": "high" | "medium" | "low", "what": "...", "fix": "..."}],
 "probe": "a cheap check to run at each eval step that would show early whether the goal is being met"}
"""


def split_target(target: str) -> tuple[Path, str | None]:
    path, _, fn = target.partition("::")
    return Path(path), fn or None


def _const(node):
    try:
        return ast.literal_eval(node)
    except Exception:  # noqa: BLE001
        return ast.unparse(node) if hasattr(ast, "unparse") else None


def _call_name(node: ast.Call) -> str:
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def scan_script(src: str, fn: str | None = None) -> dict:
    """Training-config kwargs and Modal function settings found in the script."""
    tree = ast.parse(src)
    out = {"configs": [], "modal": {}}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and CONFIG_CALL.search(_call_name(node)):
            kw = {k.arg: _const(k.value) for k in node.keywords if k.arg}
            if kw:
                out["configs"].append({"call": _call_name(node), "line": node.lineno, "kwargs": kw})
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (fn is None or node.name == fn):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and _call_name(dec) == "function":
                    kw = {k.arg: _const(k.value) for k in dec.keywords if k.arg}
                    out["modal"][node.name] = {"gpu": kw.get("gpu"), "timeout": kw.get("timeout"),
                                               "has_volumes": "volumes" in kw, "line": node.lineno}
    return out


def gpu_of(scan: dict, fn: str | None) -> tuple[str | None, int]:
    m = scan["modal"].get(fn) if fn else next(iter(scan["modal"].values()), None)
    g = (m or {}).get("gpu")
    if not isinstance(g, str):
        return None, 1
    name, _, n = g.partition(":")
    return name.upper(), int(n) if n.isdigit() else 1


def rule_findings(scan: dict, fn: str | None) -> list[dict]:
    f = []

    def add(sev, what, fix):
        f.append({"severity": sev, "what": what, "fix": fix, "source": "rule"})

    for c in scan["configs"]:
        kw, where = c["kwargs"], f"{c['call']} (line {c['line']})"
        if not TRAINER_KEYS & kw.keys():  # LoraConfig, BitsAndBytesConfig ...: not a trainer config
            continue
        ev = kw.get("eval_strategy", kw.get("evaluation_strategy"))
        save = kw.get("save_strategy")
        if ev in (None, "no"):
            add("medium", f"{where}: no evaluation during training, so only train loss is visible while it runs",
                "set eval_strategy='steps' with an eval split held out by problem, not by row")
        if save == "no":
            add("high" if ev not in (None, "no") else "medium",
                f"{where}: save_strategy='no', so only the final step survives. If eval peaks mid-run, "
                "that model is gone, and a crash or preemption loses the whole run",
                "save at the eval steps with save_total_limit=2 and load_best_model_at_end=True")
        elif ev not in (None, "no") and not kw.get("load_best_model_at_end"):
            add("low", f"{where}: checkpoints are saved but the final model is the last step, not the best eval",
                "load_best_model_at_end=True (save_steps must match eval_steps)")
        out = kw.get("output_dir")
        if isinstance(out, str) and out.startswith("/tmp") and save not in (None, "no"):
            add("high", f"{where}: checkpoints go to {out}, which is lost when the Modal container exits",
                "write checkpoints to a mounted Volume and commit it")
    for name, m in scan["modal"].items():
        if m["gpu"] and m["timeout"] is None:
            add("high", f"Modal function {name} has a GPU but no timeout. Modal's default is 5 minutes, "
                "so a training run gets killed early", "pass timeout=... to @app.function")
        if m["gpu"] and not m["has_volumes"]:
            add("medium", f"Modal function {name} mounts no Volume, so nothing it writes outlives the container",
                "mount a modal.Volume and write outputs and checkpoints there")
    return f


def _shape(text: str) -> str:
    """A prompt's format: its first few words with numbers and quoted parts blanked out."""
    t = re.sub(r"\d+", "N", text.strip().lower())
    t = re.sub(r"(['\"`]).*?\1", "S", t)
    return " ".join(t.split()[:4])


def _text_of(row: dict) -> str | None:
    if isinstance(row.get("messages"), list):
        users = [m.get("content", "") for m in row["messages"] if isinstance(m, dict) and m.get("role") == "user"]
        return users[0] if users else None
    for k in TEXT_KEYS:
        if isinstance(row.get(k), str):
            return row[k]
    return None


def data_stats(path: Path, limit: int = 200_000) -> dict:
    rows = []
    with open(path, errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    texts = [t for r in rows if isinstance(r, dict) and (t := _text_of(r))]
    shapes = collections.Counter(_shape(t) for t in texts)
    top = shapes.most_common(5)
    return {"rows": len(rows), "with_prompt": len(texts), "distinct_prompts": len(set(texts)),
            "duplicate_prompt_rate": round(1 - len(set(texts)) / len(texts), 3) if texts else None,
            "prompt_formats": len(shapes), "top_formats": [{"start": s, "share": round(n / len(texts), 3)} for s, n in top],
            "mean_prompt_chars": round(sum(map(len, texts)) / len(texts)) if texts else None}


def data_findings(s: dict) -> list[dict]:
    f = []
    if s["rows"] and s["rows"] < 1000:
        f.append({"severity": "medium", "source": "rule", "what": f"only {s['rows']} training rows",
                  "fix": "expect a narrow effect, and plan an eval that checks it carries over to other inputs"})
    if s.get("duplicate_prompt_rate") and s["duplicate_prompt_rate"] > 0.3:
        f.append({"severity": "low", "source": "rule",
                  "what": f"{s['duplicate_prompt_rate']:.0%} of rows repeat a prompt ({s['distinct_prompts']} distinct)",
                  "fix": "fine for several answers per problem, but count epochs in distinct problems"})
    top3 = sum(x["share"] for x in s["top_formats"][:3])
    if s["with_prompt"] >= 50 and top3 >= 0.8:
        starts = ", ".join(f"'{x['start']}…' {x['share']:.0%}" for x in s["top_formats"][:3])
        f.append({"severity": "high", "source": "rule",
                  "what": f"prompts are nearly one format ({starts}). The model learns that format, not the skill",
                  "fix": "rephrase part of the data in other formats (function stubs, chat requests), and eval on one held out"})
    return f


def _excerpt(src: str, limit: int = 24_000) -> str:
    return src if len(src) <= limit else src[: limit // 2] + "\n# ... (cut) ...\n" + src[-limit // 2:]


def _parse_json(text: str) -> dict | None:
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return None


def review(target: str, goal: str | None = None, data: str | None = None, backend: backends.Backend | None = None) -> dict:
    path, fn = split_target(target)
    src = path.read_text()
    scan = scan_script(src, fn)
    findings = rule_findings(scan, fn)
    stats = None
    if data:
        stats = data_stats(Path(data))
        findings += data_findings(stats)
    result = {"target": target, "goal": goal, "scan": scan, "data": stats, "issues": findings,
              "verdict": "fix_first" if any(x["severity"] == "high" for x in findings) else "go"}
    if backend is None:
        return result
    msg = (REVIEW + f"\n\n[goal]\n{goal or '(not given: infer it from the script and say so)'}\n"
           f"\n[function to run]\n{fn or '(whole script)'}\n\n[rule findings]\n{json.dumps(findings, indent=1)}\n"
           + (f"\n[training data stats]\n{json.dumps(stats, indent=1)}\n" if stats else "")
           + f"\n[script: {path.name}]\n{_excerpt(src)}")
    try:
        raw = backend.chat(msg, max_tokens=1500)
    except Exception as e:  # noqa: BLE001
        result["doctor_error"] = str(e)
        return result
    doc = _parse_json(raw)
    if not doc:
        result["doctor_raw"] = raw
        return result
    for x in doc.get("issues") or []:
        if isinstance(x, dict) and x.get("what"):
            result["issues"].append({**x, "source": "doctor"})
    order = ["go", "fix_first", "rethink"]
    v = doc.get("verdict") if doc.get("verdict") in order else "go"
    result["verdict"] = max(result["verdict"], v, key=order.index)
    result["eval_measures_goal"] = doc.get("eval_measures_goal")
    result["probe"] = doc.get("probe")
    return result


def report(r: dict) -> str:
    out = [f"preflight {r['target']}: {r['verdict'].upper()}"]
    if r.get("goal"):
        out.append(f"  goal: {r['goal']}")
    if r.get("eval_measures_goal") is False:
        out.append("  ! the planned eval does not measure the goal")
    d = r.get("data")
    if d:
        out.append(f"  data: {d['rows']} rows, {d['distinct_prompts']} distinct prompts, {d['prompt_formats']} formats")
    rank = {"high": 0, "medium": 1, "low": 2}
    for x in sorted(r["issues"], key=lambda x: rank.get(x.get("severity"), 3)):
        out.append(f"  [{x.get('severity', '?')}] {x['what']}" + (f"\n      fix: {x['fix']}" if x.get("fix") else ""))
    if r.get("probe"):
        out.append(f"  probe: {r['probe']}")
    if r.get("doctor_error"):
        out.append(f"  (doctor unavailable: {r['doctor_error']}; rules only)")
    return "\n".join(out)


def save(r: dict, run: str) -> Path:
    from .watch import RUNS_DIR
    d = RUNS_DIR / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "preflight.json").write_text(json.dumps(r, indent=1, default=str))
    return d / "preflight.json"


def add_args(ap: argparse.ArgumentParser):
    ap.add_argument("--goal", help="what the run is for, in one line; the doctor judges the plan against it")
    ap.add_argument("--data", help="a local JSONL sample of the training data, for size and format checks")
    ap.add_argument("--no-llm", action="store_true", help="rule checks only")


def main(argv=None):
    from .watch import add_backend_args
    ap = argparse.ArgumentParser(prog="rundoc preflight")
    ap.add_argument("target", help="script.py or script.py::function")
    ap.add_argument("--run", help="save the result under this run name")
    add_args(ap)
    add_backend_args(ap)
    a = ap.parse_args(argv)
    be = None if a.no_llm else backends.make(a.backend, a.model, a.endpoint)
    r = review(a.target, a.goal, a.data, be)
    print(report(r))
    if a.run:
        print(f"saved {save(r, a.run)}")
    raise SystemExit(0 if r["verdict"] == "go" else 1)
