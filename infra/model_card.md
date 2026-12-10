---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
datasets:
- huynp2/run-doctor-data
tags:
- training-logs
- monitoring
- halo
- white-circle-halo
pipeline_tag: text-generation
---

# Run Doctor 8B

Ministral-3-8B-Instruct, post-trained with [Halo](https://github.com/whitecircle/halo) SFT to read a training
run's log and return a JSON verdict: what is wrong now, what to do, and which fault is coming next. Made for the
**White Circle Halo Competition** (track ft-mistral). It is the model inside
[rundoc](https://github.com/pndh/rundoc), an open tool that watches fine-tuning and post-training runs.

This repository holds the LoRA merged into the base weights (bf16), so it loads like the base model.

## Results

Held-out windows from real public training logs; no run and no author overlap with training. Mean of 3 sampled
seeds (temperature 0.7, top_p 0.95).

| | D1 label acc | D1 forecast recall | D1 false alarms | D2 label acc | D2 forecast recall |
|---|---|---|---|---|---|
| Ministral-3-8B-Instruct (base) | 0.158 | 0.078 | 87.1% | 0.126 | 0.070 |
| **Run Doctor 8B** | **0.838** | **0.557** | **7.5%** | **0.709** | **0.554** |

Reproduce with one command from the Halo fork (branch `run-doctor`):

```bash
python competition/run_doctor/eval.py --model huynp2/run-doctor-8b
```

## Use

Through rundoc (it builds the window format the model was trained on):

```bash
pip install -e 'git+https://github.com/pndh/rundoc#egg=rundoc[tui]'
python train.py 2>&1 | rundoc tui --stdin --run my-run
```

Output format:

```json
{"status": "fault", "fault": "overfitting", "evidence": [12, 14], "diagnosis": "...",
 "action": "stop_use_best_checkpoint",
 "forecast": {"fault": "overfitting", "probability": 0.7, "horizon_steps": 40}}
```

## Training

- Data: [huynp2/run-doctor-data](https://huggingface.co/datasets/huynp2/run-doctor-data), 1,997 windows; labels
  from run outcomes, explanation text from Muse Spark 1.3.
- Halo `scripts/training/sft.py`, LoRA r32 / alpha 64 on all attention and MLP projections, lr 1e-4 cosine,
  15 warmup steps, 2 epochs (130 steps), batch 4 × 4 accumulation, max length 4,608, bf16, seed 17, one H200.
- Recipe: `competition/run_doctor/sft_rundoc.yaml` in the Halo fork.

## Limitations

More false alarms than Muse Spark 1.3 (7.5% vs 5.4% on D1). Trained mostly on supervised fine-tuning logs with
five fault labels; RL metrics and faults such as reward hacking are rare in training. On a 15-window set of rarer
faults it is no better than the base model.
