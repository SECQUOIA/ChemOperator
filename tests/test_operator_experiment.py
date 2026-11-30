"""OperatorExperiment and run_operator: spec, data cache, seed, and the after_run lifecycle."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from chem_operator.experiments import (
    ArtifactStore,
    EvaluationOutcome,
    OperatorExperiment,
    OperatorProblem,
    OperatorTrainer,
    parse_operator_args,
    reader_split,
    run_operator,
)
from chem_operator._experiments import operator_workflow
from chem_operator._experiments.tuning import TuningOutcome


class TinyFields(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        value = torch.full((1, 2, 2), float(index + 1))
        return {"x": value, "y": 2.0 * value}


class Reader:
    def close(self) -> None:
        pass


def problem(tmp_path: Path) -> OperatorProblem:
    return OperatorProblem(
        problem_id="synthetic", fields=("temperature",), units={"temperature": "K"},
        coordinates=("x", "y"), protocol="test-v1", tune_epochs=1, samples=1,
        project_root=tmp_path, data_dir=tmp_path / "data", runs_root=tmp_path / "runs",
        ray_dir=tmp_path / "ray", fingerprint=lambda data_dir, split: f"{data_dir.name}-{split}",
    )


def make_trainer(config, context):
    return OperatorTrainer(lambda _config: torch.nn.Conv2d(1, 1, kernel_size=1),
                           {"batch_size": 2, "learning_rate": 1.0e-2, **config})


def evaluate(trainer, data, context):
    prediction = trainer.predict(data, context).numpy()
    reference = np.stack([data[index]["y"].numpy() for index in range(len(data))])
    return EvaluationOutcome(
        metrics={"relative_l2": float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))},
        reconstructions={"case_ids": np.asarray((0,)), "reference": reference[:1],
                         "prediction": prediction[:1]},
        inference_seconds=0.1,
    )


def open_split(split, cache):
    return reader_split(Reader, lambda reader: TinyFields(), cache=cache)


def experiment(**overrides) -> OperatorExperiment:
    fields = dict(model_id="fno", open_split=open_split, make_trainer=make_trainer,
                  search_space={"learning_rate": 1.0e-2}, evaluate=evaluate,
                  tune_metric="best_valid_relative_l2")
    return OperatorExperiment(**(fields | overrides))


def parse(tmp_path: Path, monkeypatch, *argv: str):
    """Parse a final-training-only run, so no Ray study starts."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"learning_rate": 1.0e-2}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "model.py", "--no-tune", "--train-config", str(config), "--epochs", "1", "--plot-cases", "1",
        "--device", "cpu", "--run-id", "r", *argv,
    ])
    return parse_operator_args(problem(tmp_path))


def manifest(tmp_path: Path, *parts: str) -> dict:
    return ArtifactStore(tmp_path.joinpath("runs", "synthetic", "fno", "r", *parts)).read_manifest()


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    (
        ({"model_id": " "}, ValueError, "model_id"),
        ({"tune_metric": ""}, ValueError, "tune_metric"),
        ({"protocol": ""}, ValueError, "protocol"),
        ({"open_split": None}, TypeError, "open_split"),
        ({"make_trainer": "fno"}, TypeError, "make_trainer"),
        ({"evaluate": None}, TypeError, "evaluate"),
        ({"after_run": 1}, TypeError, "after_run"),
        ({"search_space": [("width", 1)]}, TypeError, "search_space"),
    ),
)
def test_invalid_experiments_are_rejected(overrides, error, message) -> None:
    with pytest.raises(error, match=message):
        experiment(**overrides)


def test_run_operator_records_the_problem_spec_and_the_default_seed(tmp_path, monkeypatch) -> None:
    args = parse(tmp_path, monkeypatch)
    run_operator(args, problem(tmp_path), experiment())
    recorded = manifest(tmp_path)
    assert recorded["status"] == "completed"
    assert (recorded["problem_id"], recorded["model_id"]) == ("synthetic", "fno")
    assert recorded["benchmark_protocol_id"] == "test-v1"
    assert recorded["dataset_fingerprints"] == {
        "train": "data-train", "validation": "data-valid", "test": "data-test",
    }
    assert recorded["fields"] == ["temperature"]
    assert recorded["selected_test_case_ids"] == [0]
    assert recorded["random_seed"] == 42


def test_run_operator_uses_the_experiment_protocol_and_tune_seed(tmp_path, monkeypatch) -> None:
    args = parse(tmp_path, monkeypatch, "--tune-seed", "7")
    run_operator(args, problem(tmp_path), experiment(protocol="rollout-v1"))
    recorded = manifest(tmp_path)
    assert recorded["benchmark_protocol_id"] == "rollout-v1"
    assert recorded["random_seed"] == 7


@pytest.mark.parametrize("mode", ("on", "off", "auto"))
def test_run_operator_resolves_the_data_cache_before_opening_splits(mode, tmp_path, monkeypatch) -> None:
    calls = []

    def recording(split, cache):
        calls.append((split, cache))
        return open_split(split, cache)

    args = parse(tmp_path, monkeypatch, "--data-cache", mode)
    run_operator(args, problem(tmp_path), experiment(open_split=recording))

    cached = mode != "off"  # auto caches these few bytes
    estimate = [("train", False), ("valid", False), ("test", False)] if mode == "auto" else []
    # The estimate, the test-length probe, then the final-training splits.
    assert calls == [*estimate, ("test", False), ("train", cached), ("valid", cached), ("test", cached)]
    loading = manifest(tmp_path)["provenance"]["data_loading"]
    assert (loading["data_cache"], loading["cache_data"]) == (mode, cached)


def test_after_run_runs_with_splits_closed_before_the_run_completes(tmp_path, monkeypatch) -> None:
    opened = []
    seen = []

    @contextmanager
    def tracked(split, cache):
        opened.append(split)
        try:
            yield TinyFields()
        finally:
            opened.remove(split)

    def after_run(trainer, result):
        seen.append((list(opened), ArtifactStore(result.context).read_manifest()["status"]))

    args = parse(tmp_path, monkeypatch)
    run_operator(args, problem(tmp_path), experiment(open_split=tracked, after_run=after_run))
    assert seen == [([], "running")]
    assert manifest(tmp_path)["status"] == "completed"


@pytest.mark.parametrize("error", (RuntimeError, KeyboardInterrupt))
def test_a_failing_after_run_leaves_the_run_failed(error, tmp_path, monkeypatch) -> None:
    def after_run(trainer, result):
        raise error("hook")

    args = parse(tmp_path, monkeypatch)
    with pytest.raises(error, match="hook"):
        run_operator(args, problem(tmp_path), experiment(after_run=after_run))
    recorded = manifest(tmp_path)
    assert recorded["status"] == "failed"
    assert recorded["failure"]["type"] == error.__name__


def test_after_run_runs_once_per_seed(tmp_path, monkeypatch) -> None:
    seeds = []
    args = parse(tmp_path, monkeypatch, "--seeds", "1", "2")
    run_operator(args, problem(tmp_path),
                 experiment(after_run=lambda trainer, result: seeds.append(result.context.seed)))
    assert seeds == [1, 2]
    assert manifest(tmp_path)["status"] == "completed"
    assert all(manifest(tmp_path, "seeds", seed)["status"] == "completed" for seed in ("1", "2"))


def test_a_failing_seed_hook_leaves_that_seed_and_the_parent_incomplete(tmp_path, monkeypatch) -> None:
    def after_run(trainer, result):
        if result.context.seed == 2:
            raise RuntimeError("seed 2")

    args = parse(tmp_path, monkeypatch, "--seeds", "1", "2")
    with pytest.raises(RuntimeError, match="seed 2"):
        run_operator(args, problem(tmp_path), experiment(after_run=after_run))
    assert manifest(tmp_path, "seeds", "1")["status"] == "completed"
    assert manifest(tmp_path, "seeds", "2")["status"] == "failed"
    assert manifest(tmp_path)["status"] == "failed"


def test_after_run_never_runs_without_training(tmp_path, monkeypatch) -> None:
    class FakeTuner:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def fit(self, train, validation, context, **kwargs):
            return TuningOutcome(best_config={"learning_rate": 1.0e-2}, trials=(), tuning_seconds=0.0)

    calls = []
    monkeypatch.setattr(operator_workflow, "Tuner", FakeTuner)
    monkeypatch.setattr(sys, "argv", ["model.py", "--no-train", "--device", "cpu", "--run-id", "r"])
    args = parse_operator_args(problem(tmp_path))
    run_operator(args, problem(tmp_path),
                 experiment(after_run=lambda trainer, result: calls.append(result)))
    assert calls == []
