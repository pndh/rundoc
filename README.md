# rundoc

rundoc monitors ML training runs with an LLM. It reads the training log as it is written, classifies
the run as healthy or faulty, and reports the fault type, the log lines it is based on, and a
suggested action. Alerts can be sent to Discord, and a faulty run can be stopped automatically after
saving a checkpoint.

Any OpenAI-compatible model can be used as the backend. A fine-tuned Ministral-3-8B model for
self-hosted use is in development (see `infra/`).

## Installation

```bash
git clone https://github.com/pndh/rundoc.git
cd rundoc
pip install -e .
```

Requires Python 3.10+.

## Configuration

API keys are read from environment variables or from `~/.config/rundoc/env`.

| Backend | Description | Variables |
| --- | --- | --- |
| `openrouter` | OpenRouter API | `OPENROUTER_API_KEY` |
| `mistral` | Mistral API | `MISTRAL_API_KEY` |
| `nebius` | Nebius AI Studio | `NEBIUS_API_KEY` |
| `meta` | Meta API | `META_API_KEY` |
| `local` | vLLM server at `localhost:8000` | none |
| `hosted` | Any OpenAI-compatible endpoint | `RUNDOC_ENDPOINT`, `RUNDOC_API_KEY` |

Set `RUNDOC_DISCORD_WEBHOOK` to enable Discord alerts.

## Usage

### Command line

```bash
# Watch a log file
rundoc watch --file train.log --run sft2 --backend openrouter

# Watch the output of a command
rundoc watch --cmd "modal app logs ap-XXXX" --run sft2 --backend openrouter

# Watch stdin
python train.py 2>&1 | rundoc watch --stdin --run sft2 --backend local

# Check a log once and exit
rundoc watch --file examples/grad_explosion.log --once --backend openrouter
```

`examples/` contains two logs from real runs: `grad_explosion.log` (gradient norm rose from 0.08 to
1.94 and the eval score dropped) and `healthy.log`.

### TUI

![rundoc tui on a replayed run that diverged after a 30x learning rate](docs/img/tui.png)

One screen per run: specs (collected automatically), live curves with the doctor's verdicts marked on
them, step / ETA / throughput, GPU use, and the doctor's latest diagnosis and forecast.

```bash
pip install -e '.[tui]'
python train.py 2>&1 | rundoc tui --stdin --run sft2 --backend meta
rundoc tui --run sft2                 # attach to a run that uses RundocCallback
rundoc tui --file train.log --no-doctor
```

Keys: `c` ask the doctor now, `s` twice to stop the run (the trainer saves a checkpoint first),
`l` toggle the log, `p` pause the doctor, `q` quit. Try it without a GPU on a recorded run:

```bash
python scripts/demo_replay.py examples/replays/lr_x30.json --rate 4 \
  | rundoc tui --stdin --run demo --backend meta --every 8
```

### Trainer callback

Works with Hugging Face `Trainer` and trainers built on it (TRL, Halo).

```python
from rundoc.callback import RundocCallback

trainer = Trainer(..., callbacks=[RundocCallback(run="sft2", backend="openrouter")])
```

### Auto-stop

```python
RundocCallback(run="sft2", backend="openrouter", auto_stop=2)
```

With `auto_stop=N`, rundoc writes `~/.rundoc/runs/<run>/STOP` after N consecutive stop-type verdicts
(grad explosion, NaN, overfitting, collapse, reward hacking). Every rank reads the file, saves a
checkpoint at the current step, and exits, so multi-GPU runs stop together. The default of 2 avoids
stopping on a single false positive. Stops are recorded as interventions and are excluded from
scoring.

Related options:

- `rundoc watch ... --auto-stop [N]` writes the same STOP file from outside the training process.
- `rundoc watch ... --on-fault "CMD"` runs a shell command on a stop-type fault, for jobs that do not
  use the callback (no checkpoint is saved).
- `rundoc stop <run> --why "..."` stops a run manually.

### Run records

Each check is appended to `~/.rundoc/runs/<run>/checks.jsonl` with the log window and the model's
response. Recording the actual outcome of a run turns these checks into labelled training examples.

```bash
rundoc outcome sft2 healthy --note "finished, eval improved"
rundoc outcome gdpo5 grad_explosion --at-step 620 --note "eval fell 45.9 -> 26.9"
rundoc runs
rundoc export recorded.jsonl
```

## Evaluation

Test set C contains 15 log windows from real runs, covering gradient explosion, reward hacking,
stalled jobs, a silent save failure, and healthy runs. Scored with `scripts/eval_rundoc.py`; LLM
results are the mean of 3 seeds.

| Method | Label accuracy | False alarm rate | Evidence hit rate |
| --- | --- | --- | --- |
| LLM (Meta Muse Spark 1.3) | 80% | 0% | 100% |
| Rules baseline | 60% | 22% | 0% |

The test set is small and these results are preliminary.

## Project structure

| Path | Description |
| --- | --- |
| `rundoc/watch.py` | Log tailing, check loop, alerts, run records |
| `rundoc/backends.py` | Model backends |
| `rundoc/callback.py` | Trainer callback |
| `rundoc/records.py` | Outcomes and training data export |
| `rundoc/digest.py`, `rundoc/prompt.py` | Log digest, labels, prompt, response parser |
| `rundoc/rules.py` | Rules baseline |
| `scripts/` | Test set construction and evaluation |
| `infra/` | Modal jobs for LoRA fine-tuning, merging, and evaluation |
| `examples/` | Sample logs |

## License

MIT
