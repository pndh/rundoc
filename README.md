# rundoc

A doctor for your fine-tuning and training runs. rundoc reads the training log as it is written, and
an LLM tells you when something goes wrong (loss blowing up, overfitting, NaNs, a stalled job), why,
and what to do. It can stop a bad run for you after saving a checkpoint. Works locally, with the
Hugging Face Trainer, and on Modal.

![rundoc on a run that diverged after its learning rate was set 30x too high](docs/img/tui.png)

## Install

```bash
git clone https://github.com/pndh/rundoc.git
cd rundoc
pip install -e '.[tui]'
```

Set an API key for the LLM that does the checking, as an environment variable or in `~/.config/rundoc/env`:
`OPENROUTER_API_KEY`, `MISTRAL_API_KEY`, `NEBIUS_API_KEY` or `META_API_KEY`, and pick it with
`--backend openrouter|mistral|nebius|meta`. `--backend local` uses your own vLLM server.

## Usage

**Watch any training script:**

```bash
python train.py 2>&1 | rundoc tui --stdin --run my-run --backend openrouter
```

One screen with the run's settings, live curves with the doctor's warnings on them, time left, GPU
use and the latest diagnosis. Keys: `c` check now, `s` twice to stop, `q` quit.

**Inside a Hugging Face Trainer** (also TRL):

```python
from rundoc.callback import RundocCallback

trainer = Trainer(..., callbacks=[RundocCallback(run="my-run", backend="openrouter", auto_stop=2)])
```

`auto_stop=2` stops the run, with a checkpoint saved, after two serious warnings in a row. Watch it
with `rundoc tui --run my-run`.

**On Modal:**

```bash
rundoc modal train_modal.py::sft --run my-run --backend openrouter --auto-stop -- --run my-run
```

Before launching, rundoc reviews your script for problems that waste a run (no checkpoints, no eval,
no timeout). It then watches the job, stops it if it goes wrong, and reports the cost at the end. To
let it stop with a checkpoint, add `ModalStopCallback(run=run)` from `rundoc.callback` to your
trainer.

Every check is saved under `~/.rundoc/runs/<run>/`. Record how a run really ended with
`rundoc outcome my-run healthy`, and the checks become training data for the doctor.

## License

MIT
