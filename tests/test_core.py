import json
import random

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
