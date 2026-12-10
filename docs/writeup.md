# Run Doctor: an 8B model that diagnoses training runs and warns before they fail

**Team lead: @pndh** · Track: ft-mistral (White Circle Halo) · Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`

Run Doctor reads a training run's log as it is written and says what is going wrong, why, and what to do:
loss diverging, overfitting, exploding gradients, NaNs. It also forecasts the fault that is coming next. It is
Ministral-3-8B post-trained with Halo, and it ships inside **rundoc** (github.com/pndh/rundoc), an open
tool that watches fine-tuning and post-training runs locally, inside a Hugging Face Trainer, or on Modal.

| Held-out real training logs | Base Ministral-8B | Muse Wonder 1.0 | Muse Spark 1.3 | Claude Sonnet 5.5 | GPT-5.6 Terra | **Run Doctor** |
|---|---|---|---|---|---|---|
| D1 label accuracy (300 windows) | 0.158 | 0.793 | 0.843 | 0.847 | **0.863** | 0.838 |
| D2 label accuracy (214 windows) | 0.126 | 0.617 | 0.682 | 0.664 | **0.734** | 0.709 |
| D1 forecast recall | 0.078 | 0.123 | 0.041 | 0.274 | 0.233 | **0.557** |
| D2 forecast recall | 0.070 | 0.197 | 0.127 | 0.296 | 0.190 | **0.554** |

Post-training takes the 8B model from 16% to 84% label accuracy. It beats Muse Wonder, beats Muse Spark on
D2 and matches it on D1, and catches 3 to 13 times more upcoming faults than either Muse model. GPT-5.6 Terra
names the current fault a little better (0.863 vs 0.838), but Run Doctor forecasts about twice as many of the
faults that later happen as GPT-5.6 Terra or Claude Sonnet 5.5. It raises more false alarms than Muse Spark
(details in Results).

## Why

Training runs fail in ways that are cheap to see and expensive to miss. While building this entry, the
coding agent that wrote our training code (Claude Opus 5.5) caused **34 failed or wasted launches** and at
least $45–60 of wasted compute: runs that crashed on a library version, saved no checkpoint, ran out of
memory, or kept running for 4.5 GPU-hours after they had already failed. Most of those were visible in the
log early. A watcher that reads the log, understands it and stops the run at the right moment saves real money.

General LLMs can read a log, but they make two mistakes we measured:

- An untrained 8B model flags almost everything: 87–92% of healthy windows get a fault.
- Frontier models diagnose well but rarely forecast. Muse Spark forecasts 4% of the faults that then happen,
  Claude Sonnet 5.5 and GPT-5.6 Terra 23–30%.

## What it does

rundoc turns the log into one compact window (the run so far, the recent metric lines, computed trends)
and asks the doctor for a JSON verdict:

```json
{"status": "fault", "fault": "overfitting", "evidence": [12, 14], "diagnosis": "...",
 "action": "stop_use_best_checkpoint",
 "forecast": {"fault": "overfitting", "probability": 0.7, "horizon_steps": 40}}
```

Around the doctor, rundoc adds:

- a live dashboard (`rundoc tui`)
- auto-stop with a checkpoint after two serious verdicts in a row
- a pre-launch review of the job: the script, the data, and every library call checked against the
  versions installed in the job's image
- a Modal launcher that does all of this and reports the cost

The same input builder (`rundoc/inputs.py`) makes the training data and the live input, so the model sees
in production exactly the format it was trained on.

## Data

- **Training:** 1,997 windows.
  - 1,685 come from public Hugging Face training logs (`trainer_state.json` histories).
  - 312 come from our own fault-injection runs on Modal (SmolLM2-135M/360M, Qwen2.5-0.5B), with faults
    such as learning rate ×3 to ×100, no warmup or gradient clipping, fp16, a tiny dataset, or label noise.
  - Kinds: 799 forecast windows, 499 event windows, 387 hyperparameter-sweep windows.
  - Labels: 1,435 healthy, 388 overfitting, 130 loss divergence, 22 gradient explosion, 22 NaN divergence.
- **Labels come from what happened to the run, not from a model.** Rules read the full run, including
  the part after the window. For example, overfitting means eval loss rose more than 5% above its minimum
  over at least 4 evals while train loss kept falling; NaN divergence means non-finite loss that persists.
  The forecast target is the first fault after the window, or "healthy".
- **Explanations:** Muse Spark 1.3 (Meta) wrote the diagnosis text for each window. Its label is always
  replaced with the real outcome, so Muse supplies only the explanation.
- **Splits are by author:** a hash of the run's author picks train, val or test. D1 and D2 share **no run
  and no author** with training. Data was frozen on 2026-12-07 (docs/FREEZE.md).

## Training

Halo SFT (`scripts/training/sft.py`, config `infra/sft_rundoc.yaml`):
- LoRA r32 / alpha 64 on all attention and MLP projections
- lr 1e-4 cosine, 15 warmup steps, 2 epochs
- batch 4 × 4 gradient accumulation, max length 4,608, bf16, seed 17
- one H200 on Modal, 130 optimizer steps; loss 1.04 → 0.23, token accuracy 0.77 → 0.94

rundoc itself watched this training run.

## Results

Test sets, all held out by author:
- **D1:** 300 forecast windows from 177 runs
- **D2:** 214 event windows (val + test) from 71 runs
- **C:** 15 hand-built windows covering rarer faults

Base and Run Doctor are means over 3 sampled seeds. The Muse, Claude and GPT models are one greedy pass through
an API (Claude Sonnet 5.5 and GPT-5.6 Terra through OpenRouter, reasoning off, the same prompt; `frontier.py`).

**D1**

| | Label acc | Macro F1 | False alarms | Forecast recall | Forecast precision | Forecast false alarms |
|---|---|---|---|---|---|---|
| Always "healthy" (no model) | 0.743 | 0.284 | 0% | 0 | n/a | 0% |
| Alert rules (no model) | 0.720 | 0.289 | 3.6% | 0 | n/a | 0% |
| Base Ministral-8B | 0.158 | 0.202 | 87.1% | 0.078 | 0.029 | 84.0% |
| Muse Wonder 1.0 | 0.793 | 0.540 | 12.6% | 0.123 | 0.321 | 8.0% |
| Muse Spark 1.3 | 0.843 | 0.753 | **5.4%** | 0.041 | 0.231 | **5.3%** |
| Claude Sonnet 5.5 | 0.847 | 0.543 | 5.8% | 0.274 | **0.667** | 6.7% |
| GPT-5.6 Terra | **0.863** | **0.813** | 11.2% | 0.233 | 0.630 | 6.0% |
| **Run Doctor** | 0.838 | 0.703 | 7.5% | **0.557** | 0.570 | 19.1% |

**D2**

| | Label acc | Macro F1 | False alarms | Forecast recall | Forecast precision |
|---|---|---|---|---|---|
| Always "healthy" (no model) | 0.654 | 0.158 | 0% | 0 | n/a |
| Alert rules (no model) | 0.636 | 0.312 | 6.4% | 0 | n/a |
| Base Ministral-8B | 0.126 | 0.129 | 91.9% | 0.070 | 0.077 |
| Muse Wonder 1.0 | 0.617 | 0.375 | 30.0% | 0.197 | 0.651 |
| Muse Spark 1.3 | 0.682 | 0.395 | **12.1%** | 0.127 | 0.643 |
| Claude Sonnet 5.5 | 0.664 | 0.389 | 18.6% | 0.296 | 0.824 |
| GPT-5.6 Terra | **0.734** | 0.484 | 23.6% | 0.190 | 0.750 |
| **Run Doctor** | 0.709 | **0.490** | 20.5% | **0.554** | **0.912** |

Most windows are healthy (223 of 300 in D1, 140 of 214 in D2), so a model that always answers "healthy"
already gets 0.743 label accuracy on D1. Label accuracy alone undersells the gap: the measures that separate a
doctor from a constant answer are macro F1 (Run Doctor 0.703 vs 0.284) and forecast recall (0.557 vs 0). The
alert-rules row is rundoc's no-model baseline (NaN/inf, OOM and kill keywords, stall timeout, grad-norm
threshold, eval loss rising). As shipped, its loss-spike rule calls 71% of healthy D1 windows a fault (label
accuracy 0.217), so the row shows it with that rule turned off. We chose that after seeing this eval, so the
row is optimistic for the rules. Rules have no forecast, so their forecast recall is 0.

Against frontier models: GPT-5.6 Terra names the current fault better than Run Doctor (D1 label accuracy 0.863
vs 0.838, macro F1 0.813 vs 0.703), and Claude Sonnet 5.5 is level on accuracy with fewer false alarms. Where
Run Doctor leads is the forecast: it names about twice as many of the faults that later happen (D1 forecast
recall 0.557 vs 0.274 and 0.233; D2 0.554 vs 0.296 and 0.190), with the best D2 forecast precision (0.912). It
does this as an 8B model on your own GPU. The frontier models cost $0.009 to $0.011 per check through the API,
about $6 for a 10-hour run checked every minute. Run Doctor also learned our outcome-based label definitions
in training, while the API models only read them in the prompt.

How to read the metrics:
- **False alarms:** the share of healthy windows called a fault.
- **Forecast recall:** of windows whose run later developed a fault, the share where the forecast named
  that fault.
- **Forecast precision:** of fault forecasts made, the share that were right.
- Standard deviations over seeds are at most 0.04 for Run Doctor.

## A worked example

A held-out public run (`canho/qwen3-emb-0.6b-ar-ours6k-ckpt815`), cut at step 135, when eval loss was 0.4168, 1%
above its best. Eval loss kept improving to 0.393 at step 290, then rose more than 5% above that minimum, while
train loss kept falling, at step 340: overfitting, 205 steps after the cut.

| Model | Now | Forecast | Right? |
|---|---|---|---|
| **Run Doctor** | healthy | overfitting in 155 steps (p 0.65) | yes |
| Muse Spark 1.3 | healthy | healthy (p 0.90) | no |
| Muse Wonder 1.0 | healthy | healthy (p 0.88) | no |
| Base Ministral-8B | overfitting (false alarm) | overfitting in 30 steps | no |

Over all of D1, Run Doctor's forecast was right where Muse Spark's was wrong on 47 windows, and the reverse on
26. In 24 of those 26 the run stayed healthy and Run Doctor forecast a fault (20 of them overfitting).

## Per fault

Most of the forecasting gain is on overfitting, the most common fault in public logs. On D1, Muse Spark
forecast 1 of 66 upcoming overfits; Run Doctor forecast 38 on average over 3 seeds (recall 0.57 vs 0.02 for
Spark and 0.09 for Wonder; on D2 0.55 vs 0.10 and 0.11). Label F1 per fault on D1: healthy 0.90, overfitting
0.67, loss divergence 0.54 (Spark: 0.91, 0.69, 0.67). The rare faults (gradient explosion, NaN) have 1–2
windows each in D2, so their numbers are close to anecdotes.

## RL and preference logs

194 of the 1,997 training windows (10%) come from RL or preference runs: GRPO-style (GRPO, DAPO) and
DPO logs, the ones with reward, KL, clip-ratio or chosen/rejected metrics. The held-out sets have 28 such
windows in D1 (17 runs) and 15 in D2 (5 runs). Split by that line (Run Doctor and base: mean of 3 seeds; Muse
models: 1 seed):

| D1 | SFT label acc | RL label acc | SFT false alarms | RL false alarms |
|---|---|---|---|---|
| Base Ministral-8B | 0.134 | 0.393 | 87.1% | 87.7% |
| Muse Wonder 1.0 | 0.824 | 0.500 | 11.3% | 26.3% |
| Muse Spark 1.3 | 0.853 | 0.750 | 3.9% | 21.1% |
| **Run Doctor** | **0.843** | **0.786** | **6.0%** | **22.8%** |

272 SFT windows (204 healthy), 28 RL (19 healthy). On D2 every model drops on RL windows (Run Doctor 0.36,
Spark 0.33); 8 of the 10 "healthy" D2 RL windows are 3–4 steps before a loss divergence, and Run Doctor flags
most of them as already diverging, which counts as a false alarm (80%).

Example: a healthy GRPO run of OLMo 32B at step 439, reward up from 0.35 to 0.89 with KL flat at 0.015. Run
Doctor and both Muse models say healthy; the base model called it reward hacking.

Two RL labels in D1 look wrong; our labels come from what loss and eval loss did next, a rule written for
supervised training. An RLVR run of Qwen3-1.7B logs loss 0, grad_norm 0 and reward_std 0 for 60 lines (no
learning signal) but kept going, so it is labelled healthy; Run Doctor agreed, both Muse models said collapse.
A DPO run is labelled healthy with loss 60% above its best and grad norm peaking at 9,262; Run Doctor said
loss divergence on all seeds. Relabelling both and rescoring every model: Run Doctor's RL accuracy stays
0.786 and its RL false alarms fall from 22.8% to 19.6%; Muse Spark stays 0.750; all-D1 accuracy is unchanged
(0.838). The published eval set keeps the original labels. Rules for RL faults (no learning signal, reward
collapse, KL blow-up) are the next addition to the labeller.

## A live run

We used rundoc on a separate post-training job: GRPO text-to-SQL on Qwen2.5-Coder-0.5B, 200 steps on one
L4 (about $2.50).
- Before launch, rundoc's pre-launch review caught a removed argument in a deliberately broken copy of
  the script, and a real deprecation in the real one.
- During the run it showed reward, KL, entropy and the held-out task score live.
- The model went from 0.440 to 0.528 execution accuracy on unseen Spider dev databases.
- The live doctor in that run was Muse Spark, not Run Doctor. Over 160 checks it raised 7 false alarms
  on one-step reward dips, and 14 of its replies didn't parse. Auto-stop needs two serious verdicts in a
  row, so it never fired.
- That run is now part of the corpus. RL logs like it are only 10% of Run Doctor's training data.

## Limitations

- **The labels are ours.** Run Doctor learned our label definitions in training; the Muse models only
  read them in the prompt. That is part of why it fits them better.
- **More false alarms than Muse Spark** (7.5% vs 5.4% on D1, 20.5% vs 12.1% on D2), and it forecasts
  faults on 19% of runs that stay healthy.
- **Training data is mostly supervised fine-tuning logs** with five labels. RL and preference runs are 10%
  of training; false alarms on healthy RL windows are 23% vs 6% on SFT (D1), and our loss-based labels can be
  wrong on RL logs. Faults like reward hacking or stalls are rare or absent. On C (15 windows, rarer faults) it is no
  better than base, and it misses more faults there.
- Explanations come from one teacher model.
- We did not test on proprietary training stacks or on very large runs.

## How to reproduce

One command scores any model, from the Halo fork (github.com/pndh/halo, branch `run-doctor`). It downloads
the model and the eval sets, runs D1 and D2 for 3 sampled seeds, and prints every metric as mean ± std. About
5 minutes on one H100 with vLLM, after the download; no tokens.

```bash
python competition/run_doctor/eval.py --model huynp2/run-doctor-8b
python competition/run_doctor/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16   # base
```

Training and the original evaluation, on Modal:

```bash
# training (Halo SFT on Modal)
python infra/modal_rundoc.py sft rd_v03 TRAIN=data/teacher/sft_v01_train_v3.jsonl SFT_EPOCHS=2 \
  SETS=data/eval/d1_test300_v3.jsonl,data/eval/d2_valtest_v3.jsonl,C EVAL_FLAGS=--trends SEEDS=3
# base model on the same sets
python infra/modal_rundoc.py base base_v03eval \
  SETS=data/eval/d1_test300_v3.jsonl,data/eval/d2_valtest_v3.jsonl,C EVAL_FLAGS=--trends SEEDS=3
```

Model: huggingface.co/huynp2/run-doctor-8b. Dataset: huggingface.co/datasets/huynp2/run-doctor-data.
Code: github.com/pndh/rundoc. Writeup page: rundocwriteup.lovable.app.

## Third-party materials

- Ministral-3-8B-Instruct-2512 (Mistral AI)
- Halo (White Circle)
- Public Hugging Face training logs (`trainer_state.json` files of public model repos)
- Muse Spark 1.3 (Meta API) for explanations
- Claude Sonnet 5.5 (Anthropic) and GPT-5.6 Terra (OpenAI), through OpenRouter, as baselines only
- SmolLM2 (Hugging Face) and Qwen2.5 (Alibaba) for injection runs
- Spider (CC BY-SA 4.0) for the live SQL run

## Platforms used

- **Modal:**
  - all training: Halo SFT on H200
  - evaluation: H100
  - the fault-injection runs: L4
  - the live GRPO demo: L4
  - rundoc's Modal launcher, pre-launch dependency check and auto-stop
  - about $36 on this project
- **Hugging Face:** source training logs, private results repo, model and dataset hosting.
- **Meta API:** Muse Spark 1.3 (teacher explanations, baseline, rundoc's interim doctor) and Muse Wonder
  1.0 (baseline).
- **OpenRouter:** the Claude Sonnet 5.5 and GPT-5.6 Terra baselines, one pass over D1 and D2, about $10.50;
  also one of rundoc's backends (`--backend openrouter`).
- **Lovable:** hosts this writeup.
