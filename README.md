# rundoc

A doctor for ML training runs. It reads a run's log as it streams, says whether the run is healthy,
and when it is not, names the fault, cites the log lines, and suggests an action. Alerts go to
Discord; a stop-type fault can stop the job.

The doctor is any OpenAI-compatible model. Today that is a frontier model through an API. The goal
is Run Doctor: an open 8B model (Ministral-3-8B) fine-tuned for this job, served by vLLM on your own
GPU or behind a hosted endpoint.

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

Backends (`--backend`): `openrouter`, `mistral`, `nebius` (frontier and open models by API),
`local` (vLLM at localhost:8000), `hosted` (`RUNDOC_ENDPOINT` + `RUNDOC_API_KEY`). Keys come from
the environment or `~/.config/rundoc/env`. Discord alerts: `RUNDOC_DISCORD_WEBHOOK`.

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
