"""Modal jobs for Run Doctor (deploy once, then spawn; the job survives the local client dying).

  modal deploy infra/modal_rundoc.py
  python infra/modal_rundoc.py base  <run_name>          # base Ministral on test sets A_in, A_fmt, C
  python infra/modal_rundoc.py sft   <run_name>          # Halo LoRA SFT -> merge -> eval (3 seeds)

Results and the adapter go to the HF dataset repo under runs/<run_name>. Upload failures are
reported loudly (we were bitten by a silent one).
"""
import os
import pathlib
import sys

import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").env({"PYTHONUNBUFFERED": "1"})
         .add_local_dir(ROOT, "/r", ignore=["eval_out", "**/__pycache__", "data/real_raw", "*.log", ".git"]))
app = modal.App("rundoc")
REPO = "pndhpndh/opse-v2"

COMMON = r"""set -o pipefail; mkdir -p /out /data /work; cd /r
st(){ echo "=== $* $(date -u +%H:%M:%S)"; }
sync(){ hf upload {repo} /out runs/{run} --repo-type dataset > /out/sync.log 2>&1 && echo "[sync] ok" || { echo "[sync] FAILED"; tail -3 /out/sync.log; }; }
st setup
( export UV_SYSTEM_PYTHON=0; uv venv -q --python 3.12 /venvs/vllm && uv pip install -q --python /venvs/vllm/bin/python vllm==0.34.0 ) > /out/setup_vllm.log 2>&1 & PV=$!
hf download mistralai/Ministral-3-8B-Instruct-2512-BF16 --exclude '*consolidated*' --local-dir /m > /dev/null || { st DOWNLOAD FAILED; exit 1; }
"""

EVAL = r"""wait $PV || { tail -20 /out/setup_vllm.log; st VLLM SETUP FAILED; sync; exit 1; }
st eval {model}
/venvs/vllm/bin/python scripts/eval_rundoc.py --model {model} --sets A_in,A_fmt,C --seeds {seeds} --out /out/eval 2>&1 | tee /out/eval.log | grep -E "^\[(A_in|A_fmt|C)\]|Error|Traceback" | cut -c1-400
"""


def _run(sh: str) -> str:
    import subprocess
    r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True)
    return r.stdout[-8000:] + r.stderr[-2000:]


@app.function(image=image, gpu="H100", timeout=2 * 3600, memory=64 * 1024, cpu=8, secrets=[modal.Secret.from_name("hf-pndh")])
def base(run: str, env: dict):
    os.environ.update(env)
    seeds = env.get("SEEDS", "3")
    sh = COMMON.replace("{repo}", REPO).replace("{run}", run) + EVAL.replace("{model}", "/m").replace("{seeds}", seeds) + 'st done; sync'
    return _run(sh)


@app.function(image=image, gpu="H200", timeout=4 * 3600, memory=128 * 1024, cpu=16, secrets=[modal.Secret.from_name("hf-pndh")])
def sft(run: str, env: dict):
    os.environ.update(env)
    seeds = env.get("SEEDS", "3")
    sh = COMMON.replace("{repo}", REPO).replace("{run}", run) + r"""
git clone -q https://github.com/whitecircle/halo.git /halo && (cd /halo && git checkout -q $(cat /r/infra/halo_base_commit.txt)) || { st HALO CLONE FAILED; exit 1; }
python -c "
import json
with open('/data/train.jsonl','w') as f:
    for l in open('data/train.jsonl'):
        f.write(json.dumps({'messages': json.loads(l)['messages']}) + '\n')
"
st sft; (cd /halo && PYTHONPATH=/halo torchrun --standalone --nproc_per_node=1 scripts/training/sft.py /r/infra/sft_rundoc.yaml) > /out/sft.log 2>&1 || { tail -30 /out/sft.log; st SFT FAILED; sync; exit 1; }
grep -oE "\{'loss'[^}]*\}" /out/sft.log | sed -n '1p;$p' | cut -c1-140
A=$(ls -d /work/sft/checkpoint-* | sort -V | tail -1); [ -f $A/adapter_config.json ] || { st NO ADAPTER SAVED in $A; sync; exit 1; }
cp -r $A /out/adapter; sync; st adapter uploaded
st merge $A; python infra/merge_lora.py --base /m --ckpt $A --out /merged > /out/merge.log 2>&1 || { tail -20 /out/merge.log; st MERGE FAILED; sync; exit 1; }
""" + EVAL.replace("{model}", "/merged").replace("{seeds}", seeds) + 'st done; sync'
    return _run(sh)


if __name__ == "__main__":
    kind, run = sys.argv[1], sys.argv[2]
    env = dict(a.split("=", 1) for a in sys.argv[3:])
    call = modal.Function.from_name("rundoc", kind).spawn(run, env)
    print("spawned", kind, run, call.object_id)
