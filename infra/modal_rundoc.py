"""Modal jobs for Run Doctor (deploy once, then spawn; the job survives the local client dying).

  modal deploy infra/modal_rundoc.py
  python infra/modal_rundoc.py base  <run_name>          # base Ministral on test sets A_in, A_fmt, C
  python infra/modal_rundoc.py sft   <run_name>          # Halo LoRA SFT -> merge -> eval (3 seeds)
  python infra/modal_rundoc.py publish <run_name> FROM=rd_v03   # merge, upload as huynp2/run-doctor-8b, run the judges' eval

Results and the adapter go to the HF dataset repo under runs/<run_name>. Upload failures are
reported loudly (we were bitten by a silent one).
"""
import os
import pathlib
import sys

import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").env({"PYTHONUNBUFFERED": "1"})
         .add_local_dir(ROOT, "/r", ignore=["eval_out", "**/__pycache__", "data/real_raw", "data/hf_raw", "data/hf", "data/inject", "data/issues",
                                          "data/train.jsonl", "data/teacher/*.score.json", "*.log", ".git", ".venv"]))
app = modal.App("rundoc")
REPO = "pndhpndh/opse-v2"

COMMON = r"""set -o pipefail; rm -rf /out /data /work /merged /dl /halo; mkdir -p /out /data /work; cd /r  # containers get reused: start clean
st(){ echo "=== $* $(date -u +%H:%M:%S)"; }
sync(){ hf upload {repo} /out runs/{run} --repo-type dataset > /out/sync.log 2>&1 && echo "[sync] ok" || { echo "[sync] FAILED"; tail -3 /out/sync.log; }; }
st setup
( export UV_SYSTEM_PYTHON=0; uv venv -q --python 3.12 /venvs/vllm && uv pip install -q --python /venvs/vllm/bin/python vllm==0.34.0 ) > /out/setup_vllm.log 2>&1 & PV=$!
hf download mistralai/Ministral-3-8B-Instruct-2512-BF16 --exclude '*consolidated*' --local-dir /m > /dev/null || { st DOWNLOAD FAILED; exit 1; }
"""

EVAL = r"""wait $PV || { tail -20 /out/setup_vllm.log; st VLLM SETUP FAILED; sync; exit 1; }
st eval {model}
/venvs/vllm/bin/python scripts/eval_rundoc.py --model {model} --sets "${SETS:-A_in,A_fmt,C}" $EVAL_FLAGS --seeds {seeds} --out /out/eval 2>&1 | tee /out/eval.log | grep -E "^\[[^]]*\] |Error|Traceback" | cut -c1-400
"""


OVERRIDES = ["SFT_SEED", "SFT_EPOCHS", "TRAIN", "SETS", "EVAL_FLAGS", "SEEDS", "FROM", "RUN", "MODEL_REPO"]


def _env(env: dict):
    """Warm containers keep os.environ between calls: drop every per-run override before applying this run's."""
    for k in OVERRIDES:
        os.environ.pop(k, None)
    os.environ.update(env)


def _run(sh: str) -> str:
    """Stream the job's output live (so `modal container logs` / rundoc tui can follow it) and
    return its tail."""
    import collections
    import subprocess
    tail = collections.deque(maxlen=200)
    p = subprocess.Popen(["bash", "-c", sh], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
        tail.append(line)
    p.wait()
    return "".join(tail)[-10000:]


@app.function(image=image, gpu="H100", timeout=2 * 3600, memory=64 * 1024, cpu=8, secrets=[modal.Secret.from_name("hf-pndh")])
def base(run: str, env: dict):
    _env(env)
    seeds = env.get("SEEDS", "3")
    sh = COMMON.replace("{repo}", REPO).replace("{run}", run) + EVAL.replace("{model}", "/m").replace("{seeds}", seeds) + 'st done; sync'
    return _run(sh)


@app.function(image=image, gpu="H200", timeout=3 * 3600, memory=128 * 1024, cpu=16,
              secrets=[modal.Secret.from_name("hf-pndh"), modal.Secret.from_name("rundoc-meta")])
def sft(run: str, env: dict):
    _env(env)
    os.environ["RUN"] = run
    seeds = env.get("SEEDS", "3")
    sh = COMMON.replace("{repo}", REPO).replace("{run}", run) + r"""
for t in 1 2 3 4; do rm -rf /halo; git clone -q https://github.com/whitecircle/halo.git /halo && (cd /halo && git checkout -q $(cat /r/infra/halo_base_commit.txt)) && break; echo "clone attempt $t failed"; sleep $((t * 20)); done
[ -f /halo/scripts/training/sft.py ] || { st HALO CLONE FAILED; sync; exit 1; }
python -c "
import json, os
with open('/data/train.jsonl','w') as f:
    for l in open(os.environ.get('TRAIN', 'data/train.jsonl')):
        f.write(json.dumps({'messages': json.loads(l)['messages']}) + '\n')
"
N=$(wc -l < /data/train.jsonl); echo "train rows: $N"; [ "$N" -ge 100 ] || { st TRAIN FILE MISSING OR EMPTY - redeploy after creating it; sync; exit 1; }
st sft; touch /out/sft.log
# dogfooding: rundoc (Muse doctor) watches this training run; its records sync with the run's outputs
( RUNDOC_HOME=/out/rundoc_home python -m rundoc watch --file /out/sft.log --run $RUN-sft --backend meta --every 120 > /out/rundoc_watch.log 2>&1 ) & WATCH=$!
cp /r/infra/sft_rundoc.yaml /tmp/sft.yaml
[ -n "$SFT_SEED" ] && sed -i "s/^seed: .*/seed: $SFT_SEED/" /tmp/sft.yaml
[ -n "$SFT_EPOCHS" ] && sed -i "s/^num_train_epochs: .*/num_train_epochs: $SFT_EPOCHS/" /tmp/sft.yaml
grep -E "^(seed|num_train_epochs|learning_rate):" /tmp/sft.yaml
# tee: the training log also streams to the app logs, so `rundoc tui --cmd "modal app logs rundoc"` can watch it live
(cd /halo && PYTHONPATH=/halo torchrun --standalone --nproc_per_node=1 scripts/training/sft.py /tmp/sft.yaml) 2>&1 | tee /out/sft.log || { kill $WATCH; tail -30 /out/sft.log; st SFT FAILED; sync; exit 1; }
sleep 5; kill $WATCH 2>/dev/null
grep -oE "\{'loss'[^}]*\}" /out/sft.log | sed -n '1p;$p' | cut -c1-140
A=$(ls -d /work/sft/checkpoint-* | sort -V | tail -1); [ -f $A/adapter_config.json ] || { st NO ADAPTER SAVED in $A; sync; exit 1; }
cp -r $A /out/adapter; sync; st adapter uploaded
st merge $A; python infra/merge_lora.py --base /m --ckpt $A --out /merged > /out/merge.log 2>&1 || { tail -20 /out/merge.log; st MERGE FAILED; sync; exit 1; }
""" + EVAL.replace("{model}", "/merged").replace("{seeds}", seeds) + 'st done; sync'
    return _run(sh)


@app.function(image=image, gpu="H100", timeout=2 * 3600, memory=96 * 1024, cpu=8, secrets=[modal.Secret.from_name("hf-pndh")])
def evalonly(run: str, env: dict):
    """Re-score a trained adapter (runs/<FROM>/adapter on the HF repo) on new sets: merge, then eval."""
    _env(env)
    seeds = env.get("SEEDS", "3")
    src = env["FROM"]
    sh = COMMON.replace("{repo}", REPO).replace("{run}", run) + f"""
hf download {REPO} --repo-type dataset --include "runs/{src}/adapter/*" --local-dir /dl > /dev/null || {{ st ADAPTER DOWNLOAD FAILED; exit 1; }}
st merge; python infra/merge_lora.py --base /m --ckpt /dl/runs/{src}/adapter --out /merged > /out/merge.log 2>&1 || {{ tail -20 /out/merge.log; st MERGE FAILED; sync; exit 1; }}
""" + EVAL.replace("{model}", "/merged").replace("{seeds}", seeds) + 'st done; sync'
    return _run(sh)


HALO_EVAL = pathlib.Path.home() / "halo-private/competition/run_doctor/eval.py"
pub_image = image.add_local_file(HALO_EVAL, "/halo_eval.py") if HALO_EVAL.exists() else image


@app.function(image=pub_image, gpu="H100", timeout=2 * 3600, memory=96 * 1024, cpu=8,
              secrets=[modal.Secret.from_name("hf-pndh"), modal.Secret.from_name("hf-huynp2")])
def publish(run: str, env: dict):
    """Merge runs/<FROM>/adapter, upload it as a full model to MODEL_REPO with the huynp2 token, then run the
    judges' eval command (competition/run_doctor/eval.py) on the uploaded model and on the base model, and a
    24-window smoke of its transformers fallback. Results sync to runs/<run>."""
    _env(env)
    src, dst = env.get("FROM", "rd_v03"), env.get("MODEL_REPO", "huynp2/run-doctor-8b")
    sh = COMMON.replace("{repo}", REPO).replace("{run}", run) + f"""
hf download {REPO} --repo-type dataset --include "runs/{src}/adapter/*" --local-dir /dl > /dev/null || {{ st ADAPTER DOWNLOAD FAILED; exit 1; }}
st merge; python infra/merge_lora.py --base /m --ckpt /dl/runs/{src}/adapter --out /merged > /out/merge.log 2>&1 || {{ tail -20 /out/merge.log; st MERGE FAILED; sync; exit 1; }}
cp infra/model_card.md /merged/README.md; ls /merged | head -30
st upload {dst}
( export HF_TOKEN=$HUYNP2_TOKEN; hf repos create {dst} --private --exist-ok > /dev/null 2>&1; hf upload {dst} /merged . > /out/upload.log 2>&1 ) || {{ tail -5 /out/upload.log; st UPLOAD FAILED; sync; exit 1; }}
st uploaded; wait $PV || {{ tail -20 /out/setup_vllm.log; st VLLM SETUP FAILED; sync; exit 1; }}
export HF_TOKEN=$HUYNP2_TOKEN  # the model and data repos are private until the final submission
st judge eval: {dst}
/venvs/vllm/bin/python /halo_eval.py --model {dst} --out /out/judge_ours 2>&1 | tee /out/judge_ours.log | grep -vE "INFO|WARNING|it/s" | tail -12
st judge eval: base
/venvs/vllm/bin/python /halo_eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --out /out/judge_base 2>&1 | tee /out/judge_base.log | grep -vE "INFO|WARNING|it/s" | tail -12
st transformers fallback smoke
python /halo_eval.py --model /merged --limit 24 --seeds 1 --out /out/judge_tf 2>&1 | tee /out/judge_tf.log | grep -vE "INFO|WARNING|it/s" | tail -8
st done; sync"""
    return _run(sh)


if __name__ == "__main__":
    kind, run = sys.argv[1], sys.argv[2]
    env = dict(a.split("=", 1) for a in sys.argv[3:])
    call = modal.Function.from_name("rundoc", kind).spawn(run, env)
    print("spawned", kind, run, call.object_id)
