"""Forward-only inference timing and the run timings recorded in manifests."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from chem_operator._experiments import device, runner
from chem_operator.experiments import (
    DeepONetTrainer,
    EvaluationOutcome,
    ForwardTimer,
    MetricEvent,
    OperatorExperiment,
    OperatorProblem,
    OperatorTrainer,
    RunContext,
    RunPaths,
    TrainingOutcome,
    evaluate_deeponet,
    evaluate_fields,
    parse_operator_args,
    run_operator,
)
from chem_operator.models import DeepONetTrainingConfig
from chem_operator.normalization import ZScoreNormalizer


class Clock:
    """A ``perf_counter`` stand-in that moves only when the test advances it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(device, "time", SimpleNamespace(perf_counter=clock))
    return clock


class Fields(Dataset):
    """Field cases whose reads and denormalization each take 100 s on the clock."""

    def __init__(self, clock: Clock, cases: int = 4) -> None:
        self.clock = clock
        self.cases = cases

    def __len__(self) -> int:
        return self.cases

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self.clock.now += 100.0
        return {"x": torch.full((2, 3), float(index)), "y": torch.ones(2, 3), "z": torch.linspace(0, 1, 3)}

    def denormalize_output(self, tensor: torch.Tensor) -> torch.Tensor:
        self.clock.now += 100.0
        return tensor


class OneSecondIdentity(nn.Module):
    """Identity model whose every call takes 1 s on the clock."""

    def __init__(self, clock: Clock) -> None:
        super().__init__()
        self.clock = clock

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.clock.now += 1.0
        return x


def cpu_context(tmp_path: Path) -> RunContext:
    return RunContext(paths=RunPaths(tmp_path / "run"), seed=0, dtype=torch.float32, device=torch.device("cpu"))


def test_forward_timer_synchronizes_around_and_accumulates_only_model_calls(monkeypatch, clock):
    events = []
    monkeypatch.setattr(device, "synchronize_device", lambda selected: events.append(str(selected)))
    timer = ForwardTimer("cpu")

    def model(value):
        events.append("forward")
        clock.now += 2.0
        return value * 3

    clock.now += 10.0
    assert timer(model, 4) == 12
    clock.now += 20.0
    assert timer(model, 5) == 15
    assert timer.seconds == 4.0
    assert events == ["cpu", "forward", "cpu"] * 2


def test_evaluate_fields_inference_time_excludes_reads_denormalization_and_extra_metrics(tmp_path, clock):
    def extra_metrics(*_args):
        clock.now += 100.0
        return {"diagnostic": 1.0}

    outcome = evaluate_fields(
        SimpleNamespace(model=OneSecondIdentity(clock)), Fields(clock, cases=4), cpu_context(tmp_path),
        labels=("A", "B"), coordinate_names=("z",), batch_size=2, extra_metrics=extra_metrics,
    )

    assert outcome.inference_seconds == 2.0
    assert outcome.metrics["diagnostic"] == 1.0


def test_operator_trainer_predict_times_model_calls_at_the_requested_batch_size(tmp_path, clock):
    trainer = OperatorTrainer(
        lambda config: OneSecondIdentity(clock),
        config={"epochs": 1, "batch_size": 4, "learning_rate": 1e-3},
        batch_adapter=lambda raw, device, dtype: (raw["x"].to(device=device, dtype=dtype), raw["y"], raw),
    )
    trainer.model = OneSecondIdentity(clock)
    data = Fields(clock, cases=4)
    timer = ForwardTimer("cpu")

    timed = trainer.predict(data, cpu_context(tmp_path), batch_size=1, timer=timer)

    assert timer.seconds == 4.0
    torch.testing.assert_close(timed, trainer.predict(data, cpu_context(tmp_path)))


class DeepONetCases(Dataset):
    format = "cartesian_product"

    def __init__(self, clock: Clock) -> None:
        self.clock = clock

    def __len__(self) -> int:
        return 6

    def __getitem__(self, index: int) -> dict[str, Any]:
        self.clock.now += 100.0
        return {
            "branch": torch.tensor([float(index + 1), 0.5]),
            "trunk": torch.linspace(0.0, 1.0, 4).unsqueeze(-1),
            "target": torch.ones(4, 2),
            "coordinate": np.linspace(0.0, 1.0, 4, dtype=np.float32),
            "labels": ("T", "X_0"),
        }


def test_deeponet_predict_and_evaluation_time_only_model_calls(tmp_path, clock):
    config = DeepONetTrainingConfig(
        epochs=1, batch_size=2, learning_rate=1e-3, weight_decay=0.0, loss="relative_l2", width=8,
        latent_width=4, branch_hidden_layers=1, trunk_hidden_layers=1, activation="gelu", seed=0,
    )
    trainer = DeepONetTrainer(config)
    context = cpu_context(tmp_path)
    data = DeepONetCases(clock)
    trainer.fit(data, data, context)
    forward = trainer.model.forward

    def one_second_forward(*args, **kwargs):
        clock.now += 1.0
        return forward(*args, **kwargs)

    trainer.model.forward = one_second_forward
    timer = ForwardTimer("cpu")
    trainer.predict(data, context, batch_size=3, timer=timer)
    assert timer.seconds == 2.0

    normalizer = ZScoreNormalizer(
        stats={key: {"T": 0.0 if key.startswith("mean") else 1.0, "X_0": 0.0 if key.startswith("mean") else 1.0}
               for key in ("mean", "std", "mean_delta", "std_delta")},
        variable_field_order=("T", "X_0"),
    )
    # Six cases fit in one batch at the fixed evaluation batch size.
    assert evaluate_deeponet(trainer, data, context, normalizer=normalizer).inference_seconds == 1.0


def test_run_operator_records_preprocessing_once_and_times_the_whole_evaluation(tmp_path, monkeypatch):
    evaluation_clock = Clock()
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=evaluation_clock))

    class Trainer:
        def __init__(self, config: dict[str, Any]) -> None:
            self.config = dict(config)

        def fit(self, train, valid, context):
            checkpoint = context.paths.checkpoint(".pt")
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({}, checkpoint)
            return TrainingOutcome(history=(MetricEvent(1, "val", "relative_l2", 0.1),), best_epoch=1,
                                   timings={"final_training_seconds": 1.0}, checkpoint=checkpoint,
                                   metadata={"n_params": 4})

        def resolved_config(self) -> dict[str, Any]:
            return dict(self.config)

        def reported_metrics(self) -> frozenset[str]:
            return frozenset({"best_valid_relative_l2"})

    def evaluate(trainer, data, context):
        evaluation_clock.now += 3.0
        return EvaluationOutcome({"relative_l2": 0.1}, {"case_ids": np.array([0])}, 0.5)

    for split in ("train", "valid", "test"):
        (tmp_path / f"toy_{split}.h5").write_bytes(b"h5")
    problem = OperatorProblem(
        problem_id="toy", fields=("A",), units={"A": "-"}, coordinates=("z",), protocol="toy-v1",
        tune_epochs=1, samples=1, project_root=tmp_path, data_dir=tmp_path,
        runs_root=tmp_path / "runs", ray_dir=tmp_path / "ray",
    )
    experiment = OperatorExperiment(
        model_id="toy_model", open_split=lambda split, cache: nullcontext([0]),
        make_trainer=lambda config, context: Trainer(config), search_space={},
        evaluate=evaluate, tune_metric="best_valid_relative_l2",
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"batch_size": 2, "epochs": 1}), encoding="utf-8")
    prep_timings = {"normalizer_seconds": 0.5, "pod_seconds": 1.5}

    def run(*extra: str) -> RunContext:
        argv = ["toy.py", "--no-tune", "--train-config", str(config), "--device", "cpu",
                "--data-cache", "off", *extra]
        monkeypatch.setattr("sys.argv", argv)
        return run_operator(parse_operator_args(problem), problem, experiment, prep_timings=prep_timings)

    def timings(context: RunContext) -> dict[str, Any]:
        return json.loads(context.paths.manifest.read_text(encoding="utf-8"))["timings"]

    flat = run("--run-id", "flat")
    assert timings(flat)["preprocessing_seconds"] == 2.0
    assert timings(flat)["evaluation_seconds"] == 3.0
    assert timings(flat)["inference_seconds"] == 0.5
    provenance = json.loads(flat.paths.manifest.read_text(encoding="utf-8"))["provenance"]
    assert provenance["preprocessing_timings"] == prep_timings

    parent = run("--run-id", "seeds", "--seeds", "1", "2")
    assert timings(parent)["preprocessing_seconds"] == 2.0
    assert timings(parent)["evaluation_seconds"] == 6.0
    assert timings(parent)["inference_seconds"] == 1.0
    for seed in (1, 2):
        member = timings(parent.seed_child(seed))
        assert member.get("preprocessing_seconds") is None
        assert member["evaluation_seconds"] == 3.0
