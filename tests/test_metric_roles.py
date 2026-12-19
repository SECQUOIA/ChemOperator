"""Metric roles: the tuning metric ranks trials, the checkpoint metric picks the kept epoch."""

from __future__ import annotations

from pathlib import Path

import pytest
import ray
import torch
from ray import tune
from torch.utils.data import Dataset

from chem_operator._experiments import Tuner, TuningConfig
from chem_operator.experiments import (
    DeepONetTrainer,
    LossTerm,
    OperatorTrainer,
    RunContext,
    StreamingRegressionMetrics,
    Trainer,
    ValidationHook,
)
from chem_operator.models import DeepONetTrainingConfig


class Fields(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        value = torch.full((1, 3), float(index + 1))
        return {"x": value, "y": 2.0 * value}


class Trajectories(list):
    format = "cartesian_product"


def trajectories() -> Trajectories:
    trunk = torch.linspace(0.0, 1.0, 3)[:, None]
    return Trajectories(
        {"branch": torch.tensor([float(index), 1.0]), "trunk": trunk,
         "target": torch.tensor([[1.0 + index], [2.0 - index], [3.0]]),
         "coordinate": trunk, "labels": ("u",)}
        for index in range(4)
    )


def context(tmp_path: Path, model: str) -> RunContext:
    return RunContext.create(tmp_path, problem="synthetic", model=model, run_id="r", seed=7,
                             device="cpu")


def operator_trainer(config=None, *, checkpoint_metric="data_loss", physics_weight=0.5):
    return OperatorTrainer(
        lambda _config: torch.nn.Linear(3, 3),
        {"epochs": 3, "batch_size": 2, "learning_rate": 1.0e-2, **(config or {})},
        loss_terms=(
            LossTerm("data_loss", lambda p, t, b: torch.nn.functional.mse_loss(p, t)),
            LossTerm("pde_loss", lambda p, t, b: p.square().mean(), physics_weight, physics=True),
        ),
        checkpoint_metric=checkpoint_metric,
    )


def fit_and_collect_reports(trainer, train, validation, run_context):
    """Fit with a reporter attached; return every epoch's report and the outcome."""
    reports: list[dict] = []
    trainer.reporter = lambda values: reports.append(dict(values))
    outcome = trainer.fit(train, validation, run_context)
    assert reports
    return reports, outcome


def test_regression_metric_names_match_computed_keys() -> None:
    metrics = StreamingRegressionMetrics()
    metrics.update(torch.ones(2, 3), torch.full((2, 3), 2.0))
    assert tuple(metrics.compute()) == StreamingRegressionMetrics.NAMES


@pytest.mark.parametrize("checkpoint_metric", ["data_loss", "relative_l2", "objective", "pde_loss"])
def test_operator_trainer_reports_every_declared_metric(tmp_path: Path, checkpoint_metric: str) -> None:
    trainer = operator_trainer(checkpoint_metric=checkpoint_metric)
    declared = trainer.reported_metrics()
    assert {f"valid_{checkpoint_metric}", f"best_valid_{checkpoint_metric}",
            "best_valid_relative_l2", "best_valid_objective", "valid_pde_loss"} <= declared
    reports, outcome = fit_and_collect_reports(trainer, Fields(), Fields(), context(tmp_path, "fno"))
    for report in reports:
        assert declared <= set(report), declared - set(report)
    # best_valid_<name> is every metric's value at the kept epoch, chosen by the checkpoint metric.
    by_epoch = {report["epoch"]: report for report in reports}
    for report in reports:
        kept = by_epoch[report["best_epoch"]]
        for name in trainer.validation_metric_names():
            assert report[f"best_valid_{name}"] == kept[f"valid_{name}"]
    best = min(reports, key=lambda report: report[f"valid_{checkpoint_metric}"])
    assert outcome.best_epoch == best["epoch"]
    assert outcome.metadata["checkpoint_metric"] == checkpoint_metric
    assert outcome.metrics == {f"validation_{checkpoint_metric}": best[f"valid_{checkpoint_metric}"]}


def test_operator_trainer_rejects_a_checkpoint_metric_it_does_not_compute() -> None:
    with pytest.raises(ValueError, match="not a validation metric"):
        operator_trainer(checkpoint_metric="loss")


def hooked_trainer(values, *, names=("rollout_error",)):
    """A trainer whose validation hook returns ``values[epoch - 1]`` under ``rollout_error``."""
    calls = []

    def compute(model, device, dtype):
        assert not model.training and not torch.is_grad_enabled()
        calls.append(None)
        return {"rollout_error": values[len(calls) - 1]}

    return OperatorTrainer(
        lambda _config: torch.nn.Linear(3, 3),
        {"epochs": len(values), "batch_size": 2, "learning_rate": 1.0e-2},
        loss_terms=(LossTerm("data_loss", lambda p, t, b: torch.nn.functional.mse_loss(p, t)),),
        checkpoint_metric="rollout_error",
        validation_hook=ValidationHook(names, compute),
    )


def test_validation_hook_metric_picks_the_kept_epoch(tmp_path: Path) -> None:
    trainer = hooked_trainer([3.0, 1.0, 2.0])
    assert {"valid_rollout_error", "best_valid_rollout_error"} <= trainer.reported_metrics()
    reports, outcome = fit_and_collect_reports(trainer, Fields(), Fields(), context(tmp_path, "fno"))
    # The hook value, not the loss, picks the kept epoch.
    assert outcome.best_epoch == 2
    assert [report["best_valid_rollout_error"] for report in reports] == [3.0, 1.0, 1.0]
    assert outcome.metrics == {"validation_rollout_error": 1.0}
    assert [event.value for event in outcome.history
            if event.split == "val" and event.metric == "rollout_error"] == [3.0, 1.0, 2.0]


def test_validation_hook_must_return_its_declared_names(tmp_path: Path) -> None:
    trainer = hooked_trainer([1.0], names=("rollout_error", "other"))
    with pytest.raises(KeyError, match="Validation hook returned"):
        trainer.fit(Fields(), Fields(), context(tmp_path, "fno"))


def test_validation_hook_names_cannot_shadow_other_metrics() -> None:
    with pytest.raises(ValueError, match="clash"):
        hooked_trainer([1.0], names=("relative_l2",))


@pytest.mark.parametrize("loss", ["relative_l2", "mse"])
def test_deeponet_trainer_reports_every_declared_metric(tmp_path: Path, loss: str) -> None:
    trainer = DeepONetTrainer(
        DeepONetTrainingConfig(epochs=3, width=8, latent_width=2, batch_size=2, seed=7, loss=loss)
    )
    assert isinstance(trainer, Trainer)
    term = f"normalized_{loss}_loss"
    assert trainer.checkpoint_metric == term
    declared = trainer.reported_metrics()
    assert declared == {f"train_{term}", f"valid_{term}", f"best_valid_{term}",
                        "valid_normalized_relative_l2", "best_valid_normalized_relative_l2"}
    data = trajectories()
    reports, outcome = fit_and_collect_reports(trainer, data, data, context(tmp_path, "deeponet"))
    for report in reports:
        assert declared <= set(report), declared - set(report)
        # The training loop's generic names don't leak into the report.
        assert not {"train_loss", "valid_loss", "best_valid_loss", "valid_relative_l2"} & set(report)
    best = min(reports, key=lambda report: report[f"valid_{term}"])
    assert outcome.best_epoch == best["epoch"]
    assert reports[-1][f"best_valid_{term}"] == best[f"valid_{term}"]
    assert outcome.metadata["checkpoint_metric"] == term
    # best_valid_normalized_relative_l2 is the normalized error at the kept epoch.
    by_epoch = {report["epoch"]: report for report in reports}
    for report in reports:
        kept = by_epoch[report["best_epoch"]]
        assert report["best_valid_normalized_relative_l2"] == kept["valid_normalized_relative_l2"]
        if loss == "relative_l2":
            assert report["valid_normalized_relative_l2"] == report[f"valid_{term}"]
    assert outcome.metrics == {
        f"validation_{term}": best[f"valid_{term}"],
        "validation_normalized_relative_l2": best["valid_normalized_relative_l2"],
    }
    assert {event.metric for event in outcome.history if event.split == "val"} == {
        "objective", "normalized_relative_l2"}


def tuning_config(metric: str) -> TuningConfig:
    return TuningConfig(metric=metric, num_samples=1, max_epochs=1, resume=False, verbose=0)


def test_tuner_rejects_an_unreported_metric_before_ray_starts(tmp_path: Path) -> None:
    """A DeepONet-style metric on an operator trainer fails the run, not every trial."""
    seen = []

    def factory(config, context):
        seen.append((dict(config), context.provenance.get("trial_id")))
        return operator_trainer(config)

    tuner = Tuner(factory, {"learning_rate": tune.loguniform(1.0e-4, 1.0e-2), "width": 3},
                  config=tuning_config("best_valid_loss"), dataset_factory=lambda _: (Fields(), Fields()))
    assert not ray.is_initialized()
    with pytest.raises(ValueError, match="'best_valid_loss' is not reported by OperatorTrainer"):
        tuner.fit(None, None, context(tmp_path, "fno"))
    assert not ray.is_initialized()
    # One trainer built as a trial would be: sampled hyperparameters plus the injected seed and epochs.
    [(config, trial_id)] = seen
    assert 1.0e-4 <= config["learning_rate"] <= 1.0e-2
    assert (config["width"], config["seed"], config["epochs"]) == (3, 7, 1)
    assert isinstance(trial_id, str) and trial_id


def test_tuner_requires_trainers_to_declare_their_metrics(tmp_path: Path) -> None:
    class Silent:
        def fit(self, train, validation, context):
            raise AssertionError("never trained")

    tuner = Tuner(lambda config: Silent(), {"width": 3}, config=tuning_config("best_valid_loss"))
    with pytest.raises(TypeError, match="does not implement reported_metrics"):
        tuner.fit(None, None, context(tmp_path, "custom"))
    assert not ray.is_initialized()
