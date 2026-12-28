import json
import subprocess
import sys

import pytest
import torch


def _run_multitask(dirpath):
    report = dirpath / "multitask.json"
    out = dirpath / "out"
    subprocess.run(
        [
            sys.executable,
            "scripts/train_multitask.py",
            "--epochs",
            "2",
            "--out",
            str(out),
            "--report",
            str(report),
        ],
        check=True,
        cwd=".",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return json.loads(report.read_text()), out / "multitask.pt"


@pytest.fixture(scope="module")
def repeat_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("same_seed")
    d1 = root / "run1"
    d2 = root / "run2"
    d1.mkdir(); d2.mkdir()
    r1, ck1 = _run_multitask(d1)
    r2, ck2 = _run_multitask(d2)
    return r1, ck1, r2, ck2


def test_same_seed_multitask_training_is_reproducible(repeat_runs):
    r1, ck1, r2, ck2 = repeat_runs
    for key in (
        "config",
        "n_parameters",
        "results",
        "before_similarity_raw_graph_encoder",
        "history_last",
    ):
        assert r1[key] == r2[key], f"report field differs between same-seed runs: {key}"
    s1 = torch.load(ck1, map_location="cpu", weights_only=False)["state_dict"]
    s2 = torch.load(ck2, map_location="cpu", weights_only=False)["state_dict"]
    assert s1.keys() == s2.keys()
    for key in s1:
        assert torch.equal(s1[key], s2[key]), f"weight differs: {key}"


def test_training_before_baseline_was_evaluated_without_dropout(repeat_runs):
    r1, _, _, _ = repeat_runs
    before = r1["before_similarity_raw_graph_encoder"]["all"]
    # Eval-mode value of the frozen graph encoder; the old model.train()
    # baseline with active dropout produced 0.544643 instead.
    assert before["recall@10"] == pytest.approx(0.565476)
