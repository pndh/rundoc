"""Fault-injection runs: small real SFT runs, each with one planted fault and clean twins.

The run is real (HF Trainer, real model, real data); only the fault is chosen. Every run writes
its trainer_state-style log_history, the same format as the public HF runs, so one pipeline
reads both. Labels are decided later from the measured effect against the clean twins.

  modal deploy infra/modal_inject.py
  python infra/modal_inject.py smoke              # one clean run, ~5 min
  python infra/modal_inject.py sweep pilot1       # the pilot grid
  modal volume get rundoc-inject pilot1 data/inject/   # collect

Results go to the Modal volume `rundoc-inject` under <sweep>/<run>.json.
"""
import json
import pathlib
import sys

import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", "transformers==4.57.1", "datasets==4.2.0", "accelerate==1.10.1")
         .env({"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
         .add_local_dir(ROOT / "rundoc", "/root/rundoc", ignore=["**/__pycache__"]))  # the doctor rides along
app = modal.App("rundoc-inject")
vol = modal.Volume.from_name("rundoc-inject", create_if_missing=True)

BASES = {
    "smol135": {"model": "HuggingFaceTB/SmolLM2-135M-Instruct", "lr": 1e-4, "bs": 16, "ga": 1},
    "smol360": {"model": "HuggingFaceTB/SmolLM2-360M-Instruct", "lr": 5e-5, "bs": 8, "ga": 2},
    "qwen05": {"model": "Qwen/Qwen2.5-0.5B-Instruct", "lr": 2e-5, "bs": 4, "ga": 4},  # 151k vocab: small micro-batch on L4
}

# name -> overrides. Faults are causes; what they actually did is measured afterwards.
FAULTS = {
    "clean": {},
    "lr_x3": {"lr_mult": 3},                      # a cause that usually does nothing: should stay healthy
    "lr_x30": {"lr_mult": 30},
    "lr_x60_noclip": {"lr_mult": 60, "max_grad_norm": 0.0},
    "nowarm_noclip_x10": {"lr_mult": 10, "warmup_ratio": 0.0, "max_grad_norm": 0.0},
    "fp16_x100": {"lr_mult": 100, "fp16": True},
    "overfit_tiny": {"n_train": 64, "epochs": 40},
    "overfit_dup": {"n_train": 400, "epochs": 12},
}
SEEDS = {"clean": [1, 2, 3], "lr_x30": [1, 2, 3], "overfit_tiny": [1, 2, 3]}

# pilot3: new causes, and the seed now also moves the training data slice so twins really differ
FAULTS3 = {
    "clean": {},
    "lr_x10": {"lr_mult": 10},
    "lr_x30": {"lr_mult": 30},
    "nowarm_noclip_x30": {"lr_mult": 30, "warmup_ratio": 0.0, "max_grad_norm": 0.0},
    "fp16_x100": {"lr_mult": 100, "fp16": True},
    "overfit_tiny32": {"n_train": 32, "epochs": 60},
    "label_noise": {"label_noise": 0.5},          # half the answers swapped between examples: quiet damage
    "tiny_batch": {"bs": 1, "ga": 1},              # very noisy loss that is still healthy: teaches noise != fault
}
GRIDS = {"pilot2": (FAULTS, SEEDS), "pilot3": (FAULTS3, {"clean": [1, 2, 3]})}


def grid(which: str = "pilot2"):
    faults, seeds = GRIDS[which]
    out = []
    for b in BASES:
        for f in faults:
            for seed in seeds.get(f, [1, 2]):
                out.append({"base": b, "fault": f, "seed": seed, "name": f"{b}-{f}-s{seed}", "grid": which})
    return out


@app.function(image=image, gpu="L4", timeout=40 * 60, volumes={"/vol": vol}, retries=0,
              secrets=[modal.Secret.from_name("rundoc-meta")])
def train(cfg: dict, sweep: str) -> dict:
    import math
    import time

    import torch
    from datasets import load_dataset
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer,
                              TrainerCallback, TrainingArguments)

    t0 = time.time()
    base = BASES[cfg["base"]]
    faults, _ = GRIDS[cfg.get("grid", "pilot2")]
    o = faults[cfg["fault"]]
    base = {**base, **{k: o[k] for k in ("bs", "ga") if k in o}}
    tok = AutoTokenizer.from_pretrained(base["model"])
    tok.pad_token = tok.pad_token or tok.eos_token
    ds = load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=0)
    ev = ds.select(range(200))
    n_train = o.get("n_train", 6400)
    off = 200 + (cfg["seed"] - 1) * 6400 if cfg.get("grid") == "pilot3" else 200
    tr = ds.select(range(off, off + n_train))
    if o.get("label_noise"):
        import random as _r
        rng = _r.Random(cfg["seed"])
        outs = list(tr["output"])
        idx = [i for i in range(len(outs)) if rng.random() < o["label_noise"]]
        perm = idx[:]
        rng.shuffle(perm)
        for i, j in zip(idx, perm):
            outs[i] = tr[j]["output"]
        tr = tr.remove_columns("output").add_column("output", outs)

    def fmt(e):
        msgs = [{"role": "user", "content": (e["instruction"] + "\n" + e["input"]).strip()},
                {"role": "assistant", "content": e["output"]}]
        return tok(tok.apply_chat_template(msgs, tokenize=False), truncation=True, max_length=384)

    tr = tr.map(fmt, remove_columns=tr.column_names)
    ev = ev.map(fmt, remove_columns=ev.column_names)
    fp16 = o.get("fp16", False)
    model = AutoModelForCausalLM.from_pretrained(base["model"], torch_dtype=torch.float32 if fp16 else torch.bfloat16)

    class Stop(TrainerCallback):  # a diverged run has told us all it will; don't pay for the rest
        bad = 0

        def on_log(self, args, state, control, logs=None, **kw):
            v = (logs or {}).get("loss")
            if v is not None and not math.isfinite(v):
                self.bad += 1
                if self.bad >= 5:
                    control.should_training_stop = True

    cbs = [Stop()]
    doc = None
    if cfg.get("grid") == "pilot3":  # dogfooding: rundoc watches its own data runs, records land on the volume
        import os as _os
        _os.environ["RUNDOC_HOME"] = f"/vol/{sweep}/rundoc_home"
        try:
            from rundoc.callback import RundocCallback
            doc = RundocCallback(run=cfg["name"], backend="meta", every=30)
            cbs.append(doc)
        except Exception as e:  # noqa: BLE001  the doctor must never take a run down
            print("rundoc callback unavailable:", repr(e)[:300])
    steps = 400 if "epochs" not in o else None
    args = TrainingArguments(
        output_dir="/tmp/o", per_device_train_batch_size=base["bs"], per_device_eval_batch_size=4,
        gradient_accumulation_steps=base["ga"],
        learning_rate=base["lr"] * o.get("lr_mult", 1), lr_scheduler_type="cosine",
        warmup_ratio=o.get("warmup_ratio", 0.05), max_grad_norm=o.get("max_grad_norm", 1.0), weight_decay=0.0,
        max_steps=steps or -1, num_train_epochs=o.get("epochs", 1), bf16=not fp16, fp16=fp16,
        logging_steps=5, eval_strategy="steps", eval_steps=10 if "epochs" in o else 25, save_strategy="no", report_to=[],
        seed=cfg["seed"], data_seed=cfg["seed"], dataloader_num_workers=2)
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=ev,
                      data_collator=DataCollatorForLanguageModeling(tok, mlm=False), callbacks=cbs)
    err = None
    try:
        trainer.train()
    except Exception as e:  # noqa: BLE001  a crash is an outcome too
        err = repr(e)[:500]
    st = trainer.state
    rec = {"cfg": cfg, "base_model": base["model"], "overrides": o, "error": err, "sec": round(time.time() - t0),
           "global_step": st.global_step, "max_steps": st.max_steps, "log_history": st.log_history}
    path = f"/vol/{sweep}/{cfg['name']}.json"
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, default=str)
    vol.commit()
    return {"name": cfg["name"], "steps": st.global_step, "sec": rec["sec"], "error": err}


@app.function(image=image, timeout=6 * 3600, volumes={"/vol": vol})
def sweep(name: str, only: str = "", which: str = "pilot2") -> list:
    cfgs = [c for c in grid(which) if not only or c["name"] in only.split(",")]
    done = []
    for r in train.map(cfgs, kwargs={"sweep": name}, return_exceptions=True, order_outputs=False):
        done.append(r if isinstance(r, dict) else {"error": repr(r)[:300]})
        print(json.dumps(done[-1]), flush=True)
    return done


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "smoke":  # python infra/modal_inject.py smoke <sweep> <run,names> [grid]
        f = modal.Function.from_name("rundoc-inject", "sweep")
        print(f.remote(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "pilot2"))
    elif cmd == "sweep":  # python infra/modal_inject.py sweep <sweep> [grid]
        call = modal.Function.from_name("rundoc-inject", "sweep").spawn(sys.argv[2], "", sys.argv[3] if len(sys.argv) > 3 else "pilot2")
        print("spawned", call.object_id)
    elif cmd == "grid":
        g = grid(sys.argv[2] if len(sys.argv) > 2 else "pilot2")
        print(len(g), [c["name"] for c in g])
