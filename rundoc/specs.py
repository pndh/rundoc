"""Run specs: what is being trained, how, and on what, collected without any configuration.

Three sources, merged into one flat dict (later sources only fill gaps):
  from_trainer(args, state, model, ...)  inside RundocCallback.on_train_begin (most complete)
  from_log(lines)                        the "***** Running training *****" banner HF prints, tqdm bars
  from_model_card(text)                  an HF auto-generated README ("Training hyperparameters"),
                                         so crawled Hub runs get the same spec block as live runs
plus gpu() for live device state.

spec_lines(spec) renders the compact "[spec]" block shown in the TUI. The doctor does NOT see it
yet: the fine-tuned doctor was trained without specs, so they go into its input only once the
training data carries the same block (see docs).
"""
from __future__ import annotations

import re
import shutil
import subprocess

KEYS = ("model", "params", "trainable", "peft", "lr", "scheduler", "warmup", "optim", "weight_decay",
        "max_grad_norm", "per_device_batch", "grad_accum", "world_size", "batch", "seq_len", "precision",
        "epochs", "max_steps", "examples", "trainer", "gpu", "gpu_mem_gb", "versions", "seed")


def merge(*specs: dict | None) -> dict:
    out: dict = {}
    for s in specs:
        for k, v in (s or {}).items():
            if v not in (None, "", 0) and k not in out:
                out[k] = v
    return out


def _num(x: str) -> float | int | None:
    x = x.replace(",", "").strip()
    try:
        return int(x)
    except ValueError:
        try:
            return float(x)
        except ValueError:
            return None


# ---------------------------------------------------------------- from a live HF Trainer


def from_trainer(args=None, state=None, model=None, train_dataloader=None) -> dict:
    s: dict = {}
    if args is not None:
        g = lambda k, d=None: getattr(args, k, d)  # noqa: E731
        sched = g("lr_scheduler_type")
        s.update(lr=g("learning_rate"), scheduler=getattr(sched, "value", sched),
                 warmup=g("warmup_steps") or (f"{g('warmup_ratio'):g} of steps" if g("warmup_ratio") else None),
                 optim=getattr(g("optim"), "value", g("optim")), weight_decay=g("weight_decay"),
                 max_grad_norm=g("max_grad_norm"), per_device_batch=g("per_device_train_batch_size"),
                 grad_accum=g("gradient_accumulation_steps"), world_size=g("world_size"),
                 seq_len=g("max_length") or g("max_seq_length") or g("max_completion_length"),
                 precision="bf16" if g("bf16") else "fp16" if g("fp16") else "fp32",
                 epochs=g("num_train_epochs"), seed=g("seed"), trainer=type(args).__name__.replace("Config", "").replace("TrainingArguments", "") or None)
        if s["per_device_batch"] and s["grad_accum"]:
            s["batch"] = s["per_device_batch"] * s["grad_accum"] * (s["world_size"] or 1)
        if g("max_steps", -1) and g("max_steps", -1) > 0:
            s["max_steps"] = g("max_steps")
    if state is not None and getattr(state, "max_steps", 0):
        s["max_steps"] = state.max_steps
    if train_dataloader is not None:
        try:
            s["examples"] = len(train_dataloader.dataset)
        except Exception:  # noqa: BLE001
            pass
    if model is not None:
        try:
            ps = list(model.parameters())
            s["params"] = sum(p.numel() for p in ps)
            s["trainable"] = sum(p.numel() for p in ps if p.requires_grad)
        except Exception:  # noqa: BLE001
            pass
        cfg = getattr(model, "config", None)
        s["model"] = getattr(cfg, "_name_or_path", None) or type(model).__name__
        pc = getattr(model, "peft_config", None)
        if pc:
            c = next(iter(pc.values()))
            s["peft"] = f"{getattr(c, 'peft_type', 'peft')} r{getattr(c, 'r', '?')} alpha {getattr(c, 'lora_alpha', '?')}".replace("PeftType.", "")
            base = getattr(c, "base_model_name_or_path", None)
            if base:
                s["model"] = base
    s["versions"] = versions()
    return {k: v for k, v in s.items() if v not in (None, "")}


def versions() -> str:
    from importlib.metadata import PackageNotFoundError, version
    out = []
    for p in ("torch", "transformers", "trl", "peft", "deepspeed", "vllm"):
        try:
            out.append(f"{p} {version(p)}")
        except PackageNotFoundError:
            pass
    return ", ".join(out)


# ---------------------------------------------------------------- from log text

BANNER = {
    "examples": r"Num examples\s*=\s*([\d,]+)",
    "epochs": r"Num Epochs\s*=\s*([\d,.]+)",
    "per_device_batch": r"Instantaneous batch size per device\s*=\s*([\d,]+)",
    "batch": r"Total train batch size \(w\. parallel, distributed & accumulation\)\s*=\s*([\d,]+)",
    "grad_accum": r"Gradient Accumulation steps\s*=\s*([\d,]+)",
    "max_steps": r"(?:Total optimization steps|max_steps)\s*=\s*([\d,]+)",
    "trainable": r"Number of trainable parameters\s*=\s*([\d,]+)",
}
PEFT_LINE = re.compile(r"trainable params:\s*([\d,]+)\s*\|\|\s*all params:\s*([\d,]+)")
RUN_LINE = re.compile(r"run=(\S+)")
MODEL_LINE = re.compile(r"(?:model(?:_name_or_path)?|base_model)\s*[:=]\s*['\"]?([\w.\-]+/[\w.\-]+)")
LR_FIRST = re.compile(r"['\"]?learning_rate['\"]?\s*[:=]\s*['\"]?([\d.e\-+]+)")


def from_log(lines: list[str]) -> dict:
    s: dict = {}
    text = "\n".join(lines[:400])
    for k, pat in BANNER.items():
        m = re.search(pat, text)
        if m:
            s[k] = _num(m.group(1))
    m = PEFT_LINE.search(text)
    if m:
        s["trainable"], s["params"] = _num(m.group(1)), _num(m.group(2))
    m = MODEL_LINE.search(text)
    if m:
        s["model"] = m.group(1)
    lrs = [float(x) for x in LR_FIRST.findall("\n".join(lines)) if _num(x) is not None]
    if lrs:
        s["lr"] = f"peak {max(lrs):.3g}"
    return {k: v for k, v in s.items() if v is not None}


# ---------------------------------------------------------------- from an HF model card

CARD = {
    "lr": "learning_rate", "per_device_batch": "train_batch_size", "seed": "seed",
    "grad_accum": "gradient_accumulation_steps", "batch": "total_train_batch_size",
    "optim": "optimizer", "scheduler": "lr_scheduler_type", "warmup": "lr_scheduler_warmup_(?:ratio|steps)",
    "epochs": "num_epochs", "max_steps": "training_steps", "precision": "mixed_precision_training",
    "world_size": "num_devices",
}


def from_model_card(text: str) -> dict:
    """Parse the hyperparameter list and front matter of an auto-generated HF model card."""
    s: dict = {}
    for k, key in CARD.items():
        m = re.search(rf"^-\s*{key}:\s*(.+)$", text, re.M)
        if m:
            v = m.group(1).strip()
            s[k] = _num(v) if _num(v) is not None else v.split(" with ")[0][:60]
    m = re.search(r"^base_model:\s*\n?\s*-?\s*([\w.\-]+/[\w.\-]+)", text, re.M)
    if m:
        s["model"] = m.group(1)
    if re.search(r"^library_name:\s*peft", text, re.M):
        s["peft"] = "LoRA"
    vs = re.findall(r"^-\s*(Transformers|Pytorch|PEFT|TRL)\s+([\w.+]+)", text, re.M)
    if vs:
        s["versions"] = ", ".join(f"{a.lower()} {b}" for a, b in vs)
    return s


# ---------------------------------------------------------------- live GPU state


def gpu() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return []
    gs = []
    for ln in out.strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 4:
            gs.append({"name": p[0], "util": _num(p[1]), "mem_used": _num(p[2]), "mem_total": _num(p[3]),
                       "temp": _num(p[4]) if len(p) > 4 else None, "power": _num(p[5]) if len(p) > 5 else None})
    return gs


# ---------------------------------------------------------------- rendering


def human(n) -> str:
    if not isinstance(n, (int, float)):
        return str(n)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= div:
            return f"{n / div:.3g}{suf}"
    return f"{n:g}"


def spec_lines(s: dict) -> list[str]:
    """Compact, stable rendering: one fact group per line, missing facts left out."""
    out = []
    if s.get("model") or s.get("params"):
        m = s.get("model", "model ?")
        if s.get("params"):
            m += f" ({human(s['params'])} params"
            if s.get("trainable"):
                m += f", {human(s['trainable'])} trainable = {100 * s['trainable'] / s['params']:.2g}%"
            m += ")"
        elif s.get("trainable"):
            m += f" ({human(s['trainable'])} trainable)"
        out.append(m + (f", {s['peft']}" if s.get("peft") else ""))
    opt = []
    if s.get("lr") is not None:
        opt.append(f"lr {s['lr']:.3g}" if isinstance(s["lr"], float) else f"lr {s['lr']}")
    for k, lab in (("scheduler", ""), ("warmup", "warmup "), ("optim", ""), ("weight_decay", "wd "), ("max_grad_norm", "clip ")):
        if s.get(k) not in (None, ""):
            opt.append(f"{lab}{s[k]}")
    if opt:
        out.append(", ".join(opt))
    b = []
    if s.get("batch"):
        parts = [str(s[k]) for k in ("per_device_batch", "grad_accum", "world_size") if s.get(k)]
        b.append(f"batch {s['batch']}" + (f" ({' x '.join(parts)})" if len(parts) > 1 else ""))
    elif s.get("per_device_batch"):
        b.append(f"batch {s['per_device_batch']}/device")
    for k, lab in (("seq_len", "seq "), ("precision", ""), ("epochs", "epochs "), ("max_steps", "steps "), ("examples", "examples ")):
        if s.get(k) not in (None, ""):
            b.append(f"{lab}{human(s[k]) if k == 'examples' else s[k]}")
    if b:
        out.append(", ".join(b))
    if s.get("gpu"):
        out.append(f"{s['gpu']}" + (f", {s['gpu_mem_gb']} GB" if s.get("gpu_mem_gb") else ""))
    if s.get("versions"):
        out.append(s["versions"])
    return out
