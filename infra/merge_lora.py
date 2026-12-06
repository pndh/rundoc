"""Merge a Halo/PEFT LoRA checkpoint into Ministral 3 and save a plain HF model dir vLLM can load (Halo venv).

Usage: python merge_lora.py --base <base_dir> --ckpt <run>/lora/checkpoint-N --out <dir>
If the checkpoint is already a full model (no adapter_config.json), it is used as-is (symlinked).
"""
import argparse
import glob
import os
import shutil

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(os.path.join(a.ckpt, "adapter_config.json")):
        print(f"[merge] {a.ckpt} has no adapter_config.json; treating it as a full model")
        for f in glob.glob(os.path.join(a.ckpt, "*")):
            dst = os.path.join(a.out, os.path.basename(f))
            if not os.path.exists(dst):
                os.symlink(f, dst)
    else:
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map="cuda")
        model = PeftModel.from_pretrained(model, a.ckpt).merge_and_unload()
        model.save_pretrained(a.out, safe_serialization=True, max_shard_size="5GB")
        print(f"[merge] merged {a.ckpt} -> {a.out}")
    # tokenizer / processor / chat template from the base release, so vLLM renders prompts identically
    for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
              "processor_config.json", "generation_config.json", "tekken.json", "params.json", "SYSTEM_PROMPT.txt"]:
        src = os.path.join(a.base, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(a.out, f))


if __name__ == "__main__":
    main()
