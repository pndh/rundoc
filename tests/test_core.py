import json
import random
from pathlib import Path

from rundoc.digest import digest, evidence_lines, render
from rundoc.prompt import ACTIONS, FAULTS, answer, parse
from rundoc.rules import rules_watch
from rundoc.sim import TRAIN_FAULTS, make_example


def test_digest_collapses_progress_and_keeps_sources():
    raw = [f"Processed prompts: {i}%|##| {i}/100" for i in range(50)] + ["torch.OutOfMemoryError: CUDA out of memory."]
    lines = digest(raw)
    assert len(lines) == 2
    assert "[×50 similar]" in lines[0].text
    assert evidence_lines(lines, {50}) == [2]


def test_digest_compacts_long_metric_dicts():
    keys = ", ".join(f"'k{i}': '{i}.0'" for i in range(60))
    lines = digest(["{'loss': '0.5', 'grad_norm': '1.2', " + keys + "}"])
    assert lines[0].text.startswith("{loss: 0.5, grad_norm: 1.2")
    assert len(lines[0].text) <= 220


def test_answer_roundtrip_and_actions():
    for f in FAULTS:
        d = parse("noise " + answer(f, [3, 4], "x") + " trailing")
        assert d["fault"] == f and d["action"] == ACTIONS[f]
    assert parse("not json") is None
    assert parse('{"fault": "made_up"}') is None


def test_every_fault_simulates_with_evidence():
    rng = random.Random(0)
    for job, faults in TRAIN_FAULTS.items():
        for f in faults + ["healthy"]:
            ex = {}
            for _ in range(20):
                ex = make_example(rng, f, job, "plain" if job != "eval" else "eval")
                if ex:
                    break
            assert ex, (job, f)
            assert ex["window"].startswith("job: ")
            assert (f == "healthy") == (not ex["evidence"])


def test_rules_catch_oom_and_nan():
    oom = "Log window:\njob: x | now: 00:00:00 | last line: 1 s ago\nL1: torch.OutOfMemoryError: CUDA out of memory."
    assert rules_watch(oom)["fault"] == "oom"
    nan = "Log window:\njob: x | now: 00:00:00 | last line: 1 s ago\n" + "\n".join(
        f"L{i}: step {i} | loss {'nan' if i > 8 else 0.5} | grad_norm 1.0" for i in range(1, 11))
    assert rules_watch(nan)["fault"] == "divergence_nan"


def test_forecast_parse_and_last_step():
    from rundoc.digest import last_step
    from rundoc.prompt import forecast_of
    v = parse(answer("healthy", [], "ok", {"fault": "grad_explosion", "probability": 1.7, "horizon_steps": 300}))
    assert forecast_of(v) == {"fault": "grad_explosion", "probability": 1.0, "horizon_steps": 300}
    assert forecast_of({"forecast": {"fault": "nope"}}) is None
    assert last_step(["{'loss': 1.0, 'step': 40}", "junk"]) == 40
    assert last_step([" 37%|███ | 150/400 [01:02<02:00]"]) == 150


def test_labels_forecast_intervention_censoring():
    from rundoc.records import label_checks, score_run
    cs = [{"step": s, "verdict": {"fault": "healthy"}} for s in (100, 200, 300, 400)]
    cs[1]["verdict"] = {"fault": "healthy", "forecast": {"fault": "grad_explosion", "probability": 0.8, "horizon_steps": 200}}
    o = {"label": "grad_explosion", "at_step": 300}
    labs = label_checks(cs, o, [])
    assert [l["now"] for l in labs] == ["healthy", "healthy", "grad_explosion", "grad_explosion"]
    assert labs[0]["target"] == {"fault": "grad_explosion", "horizon_steps": 200}
    r = score_run(cs, o, [])
    assert r["warned_before"] and r["lead_steps"] == 100
    labs = label_checks(cs, o, [{"step": 150, "what": "lr down"}])
    assert [l["intervened"] for l in labs] == [False, True, True, True]
    cen = label_checks(cs, {"label": "healthy", "censored": True}, [])
    assert all(l["target"] is None for l in cen)


def test_metric_lines_are_not_collapsed():
    raw = [str({"loss": 2.0 - i / 100, "grad_norm": 1.0, "learning_rate": 1e-5, "step": i}) for i in range(30)]
    raw += [f"Processed prompts: {i}%|##| {i}/100" for i in range(20)]
    lines = digest(raw)
    assert len(lines) == 31


class _FakeBackend:
    name, model, usage_in, usage_out = "fake", "fake", 0, 0

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, content, **kw):
        return self.replies.pop(0)


def test_auto_stop_needs_a_streak_and_logs_intervention(tmp_path, monkeypatch):
    import rundoc.watch as W
    monkeypatch.setattr(W, "RUNS_DIR", tmp_path)
    bad = answer("grad_explosion", [1], "grad norm 40x")
    ok = answer("healthy", [], "fine")
    doc = W.Doctor("r1", _FakeBackend([bad, ok, bad, bad]), quiet=True, auto_stop=2)
    lines = ["{'loss': 1.0, 'grad_norm': 1.0, 'step': 10}"]
    doc.check(lines, 1, 1)
    doc.check(lines, 1, 1)          # healthy in between resets the streak
    doc.check(lines, 1, 1)
    assert not (tmp_path / "r1" / "STOP").exists()
    doc.check(lines, 1, 1)          # second stop-type verdict in a row
    stop = json.loads((tmp_path / "r1" / "STOP").read_text())
    assert stop["fault"] == "grad_explosion" and stop["step"] == 10
    iv = [json.loads(l) for l in open(tmp_path / "r1" / "interventions.jsonl")]
    assert iv[0]["auto"] and iv[0]["step"] == 10


def test_forecast_labels_one_step_before_crash_and_unknown_tail():
    from rundoc.forecast import AFTER, NEGATIVE, POSITIVE, UNKNOWN, entry_from_line, first_event, label
    tr = [{"step": s, "loss": 1.0, "grad_norm": 1.0} for s in range(0, 500, 10)]
    tr[30]["grad_norm"] = float("nan")                      # event at step 300
    e = first_event(tr)
    assert e == 300
    assert label(299, e, 490) == POSITIVE                   # one step before the crash: not healthy
    assert label(200, e, 490) == POSITIVE                   # exactly 100 steps before
    assert label(199, e, 490) == NEGATIVE                   # event lands past the horizon
    assert label(300, e, 490) == AFTER
    assert label(450, None, 490) == UNKNOWN                 # log ends before the horizon closes
    assert label(390, None, 490) == NEGATIVE
    assert entry_from_line("L3: {'loss': nan, 'grad_norm': inf, 'step': 7}")["step"] == 7
    assert first_event([entry_from_line("L3: {'loss': nan, 'grad_norm': 1.0, 'step': 7}")]) == 7


def test_forecast_export_from_recorded_checks(tmp_path, monkeypatch):
    import rundoc.watch as W
    from rundoc import forecast
    monkeypatch.setattr(W, "RUNS_DIR", tmp_path)
    d = tmp_path / "r"; d.mkdir()
    rows = []
    for s in (100, 250, 380, 420):
        win = "\n".join(f"L{i}: {{'loss': {'nan' if st >= 400 else 1.0}, 'step': {st}}}"
                        for i, st in enumerate(range(s - 40, s + 1, 10), 1))
        rows.append({"step": s, "window": win, "verdict": None, "backend": "x", "model": "x"})
    (d / "checks.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "f.jsonl"
    forecast.export([str(out), "--horizon", "100"])
    got = {json.loads(l)["step"]: json.loads(l)["label"] for l in open(out)}
    assert got == {100: "negative", 250: "negative", 380: "positive", 420: "after"}


def test_metrics_parse_and_state():
    from rundoc.metrics import RunState, parse_line
    r = parse_line("{'loss': '0.9342', 'grad_norm': '3.95', 'learning_rate': '2e-05', 'epoch': 0.1, 'step': 40}")
    assert r["loss"] == 0.9342 and r["step"] == 40
    assert parse_line("step 5 | loss=nan grad_norm=inf")["loss"] != parse_line("step 5 | loss=nan grad_norm=inf")["loss"]
    assert parse_line("Loading weights from disk") is None
    st = RunState()
    for ln in ["  Total optimization steps = 400", "{'loss': 2.0, 'grad_norm': 1.0, 'step': 10}",
               " 3%|  | 12/400 [00:10<05:00,  1.20it/s]", "{'loss': 1.5, 'grad_norm': 1.1, 'step': 20}"]:
        st.feed(ln)
    assert st.max_steps == 400 and st.step == 20
    assert st.series("loss") == ([10.0, 20.0], [2.0, 1.5])


def test_specs_sources():
    from rundoc import specs
    card = ("---\nbase_model: Qwen/Qwen2.5-7B\nlibrary_name: peft\n---\n### Training hyperparameters\n"
            "- learning_rate: 0.0002\n- train_batch_size: 4\n- gradient_accumulation_steps: 8\n"
            "- total_train_batch_size: 32\n- lr_scheduler_type: cosine\n- num_epochs: 3\n")
    c = specs.from_model_card(card)
    assert c["model"] == "Qwen/Qwen2.5-7B" and c["lr"] == 0.0002 and c["batch"] == 32 and c["peft"] == "LoRA"
    log = specs.from_log(["***** Running training *****", "  Num examples = 12,000", "  Total optimization steps = 1,125",
                          "trainable params: 40,370,176 || all params: 7,655,986,688 || trainable%: 0.5273"])
    assert log["examples"] == 12000 and log["max_steps"] == 1125 and log["params"] == 7655986688
    lines = specs.spec_lines(specs.merge(c, log))
    assert lines[0].startswith("Qwen/Qwen2.5-7B (7.66B params, 40.4M trainable")


def test_no_train_serve_skew():
    """A run fed through the training-data path and through the live paths gives the same input."""
    import importlib.util
    import random
    from rundoc.inputs import build_window, fmt_entry
    from rundoc.watch import Tail
    spec = importlib.util.spec_from_file_location("build_hf", Path(__file__).parent.parent / "scripts" / "build_hf.py")
    bh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bh)
    rng = random.Random(1)
    H = []
    for i in range(1, 91):  # sorted keys and floats, like a trainer_state.json from the Hub
        H.append({"epoch": i / 90, "grad_norm": rng.uniform(0.5, 3) * (40 if i == 70 else 1),
                  "learning_rate": 1e-4 * min(1, i / 10), "loss": 2.5 / (1 + i / 20) + rng.uniform(0, 0.05), "step": i * 5})
        if i % 15 == 0:
            H.append({"epoch": i / 90, "eval_loss": 2.0 / (1 + i / 30), "eval_runtime": 3.2, "step": i * 5})
    H[80]["loss"] = float("nan")
    train = bh.window("myrun", H, len(H) - 1)
    # live callback: on_log dicts in Trainer order, values as strings (newer transformers)
    cb = Tail()
    for e in H:
        logs = {k: str(v) for k, v in e.items() if k != "step"}
        logs = dict(reversed(list(logs.items())))
        cb.push(fmt_entry({**logs, "step": e["step"]}))
    lines, _, _ = cb.snapshot()
    assert build_window(lines, "myrun", "10 s", cb.state.rows_copy()) == train
    # live stdout: the dicts as printed, with tqdm bars between them
    so = Tail()
    for e in H:
        so.push(" 40%|████      | {}/450 [00:10<00:15,  9.10it/s]".format(e["step"]))
        so.push(str(e))
    lines, _, _ = so.snapshot()
    assert build_window(lines, "myrun", "10 s", so.state.rows_copy()) == train
    assert "[history] 450 steps logged; loss first" in train and "[trend]" in train
