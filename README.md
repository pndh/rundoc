# rundoc

A doctor for ML training runs. It reads a run's log as it streams, says whether the run is healthy,
and when it is not, names the fault, cites the log lines, and suggests an action. Alerts go to
Discord.

The doctor is any OpenAI-compatible model. Today that is a frontier model through an API. The goal
is Run Doctor: an open 8B model (Ministral-3-8B) fine-tuned for this job, served by vLLM on your own
GPU or behind a hosted endpoint.

## Try it in 30 seconds

Two real job logs ship in `examples/`: one GRPO run whose gradient norm climbed from 0.08 to 1.94
and whose eval score then dropped, and one healthy eval job. With any backend key set:

```bash
pip install -e .
rundoc watch --file examples/grad_explosion.log --once --backend openrouter
rundoc watch --file examples/healthy.log --once --backend openrouter
```

## Use

```bash
pip install -e .

# watch any log: a file, a command's output, or stdin
rundoc watch --file train.log --run sft2 --backend openrouter
rundoc watch --cmd "modal app logs ap-XXXX" --run sft2 --backend openrouter
python train.py 2>&1 | rundoc watch --stdin --run sft2 --backend local
```

Inside a Hugging Face / TRL / Halo trainer:

```python
from rundoc.callback import RundocCallback
trainer = Trainer(..., callbacks=[RundocCallback(run="sft2", backend="openrouter")])
```

### Auto-stop: save a checkpoint, then stop

```python
RundocCallback(run="sft2", backend="meta", auto_stop=2)   # stop after 2 stop-type verdicts in a row
```

When the doctor calls a stop-type fault (grad explosion, NaN, overfitting, collapse, reward hacking)
twice in a row, rundoc writes `~/.rundoc/runs/<run>/STOP`. Every rank sees it, saves a checkpoint at
the current step and stops together, so multi-GPU runs don't hang. Two in a row, not one, so a single
false alarm never kills a run. The stop is logged as an intervention: export and scoring then treat
it as "we acted", not as a wrong prediction.

- `rundoc watch ... --auto-stop [N]` triggers the same stop from outside the process. A trainer that
  uses the callback picks it up. For jobs without it, `--on-fault "modal app stop -y ap-XXXX"` runs as
  well (no checkpoint save in that case).
- `rundoc stop <run> --why "..."` stops a run by hand, the same way.

Backends (`--backend`): `openrouter`, `mistral`, `nebius`, `meta` (frontier and open models by API),
`local` (vLLM at localhost:8000), `hosted` (`RUNDOC_ENDPOINT` + `RUNDOC_API_KEY`). Keys come from
the environment or `~/.config/rundoc/env`. Discord alerts: `RUNDOC_DISCORD_WEBHOOK`.

## How well it works so far

Test set C is 15 log windows from real runs (gradient blow-ups, reward hacking, stalled clients,
a silent save failure, and healthy runs). It is small, so treat these as early numbers. Scored with
`scripts/eval_rundoc.py`, mean of 3 seeds for the LLM:

| Doctor | Label accuracy | False alarms on healthy runs | Cites the right log lines |
| --- | --- | --- | --- |
| LLM doctor (Meta Muse Spark 1.3) | 80% | 0% | 100% |
| Rules baseline (typical alert thresholds) | 60% | 22% | 0% |

The fine-tuned Ministral-3-8B doctor is in progress (`infra/`) and will be added to this table.

## Every run becomes training data

Each check is saved to `~/.rundoc/runs/<run>/checks.jsonl` with the exact log window the doctor saw
and what it said. When the run's real outcome is known, record it; the windows become labelled
examples, checked against what actually happened rather than against the doctor's own opinion.

```bash
rundoc outcome sft2 healthy --note "finished, eval improved"
rundoc outcome gdpo5 grad_explosion --from-check 7 --note "eval fell 45.9 -> 26.9"
rundoc runs
rundoc export recorded.jsonl
```

## Layout

| Path | What |
| --- | --- |
| `rundoc/watch.py` | log tailing, the check loop, alerts, run records |
| `rundoc/backends.py` | where the doctor runs (API or our model) |
| `rundoc/callback.py` | Trainer callback |
| `rundoc/records.py` | outcomes and export to training data |
| `rundoc/digest.py`, `prompt.py` | log window digest, labels, prompt, reply parser |
| `rundoc/rules.py` | rules baseline (typical alert thresholds) |
| `scripts/` | build simulated and real test sets, score any doctor on them |
| `infra/` | Modal jobs: Halo LoRA SFT of Ministral, merge, 3-seed eval |
