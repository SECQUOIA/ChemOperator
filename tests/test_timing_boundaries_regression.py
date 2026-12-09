"""Regression tests for standardized offline, inference, and evaluation timing boundaries."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from chem_operator.experiments import (
    ArtifactValidationError,
    EvaluationOutcome,
    MetricEvent,
    OperatorExperiment,
    OperatorProblem,
    OperatorTrainer,
    RunContext,
    RunPaths,
    TrainingOutcome,
    evaluate_deeponet,
    evaluate_fields,
    offline_cost_seconds,
    run_operator,
)
from chem_operator.normalization import ZScoreNormalizer


class _SlowDenormFieldDataset(Dataset):
    """Field dataset whose denormalization and item reads sleep appreciably."""

    def __init__(self, n_cases: int = 4, sleep_denorm: float = 0.04, sleep_item: float = 0.01) -> None:
        self.n_cases = n_cases
        self.sleep_denorm = sleep_denorm
        self.sleep_item = sleep_item

    def __len__(self) -> int:
        return self.n_cases

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.sleep_item > 0:
            time.sleep(self.sleep_item)
        return {
            "x": torch.ones(2, 8, dtype=torch.float32) * float(index + 1),
            "y": torch.ones(2, 8, dtype=torch.float32) * float(index + 1),
            "z": torch.linspace(0.0, 1.0, 8, dtype=torch.float32),
        }

    def denormalize_output(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.sleep_denorm > 0:
            time.sleep(self.sleep_denorm)
        return tensor


class _IdentityModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_evaluate_fields_excludes_dataloader_and_denorm_from_inference_seconds(
    tmp_path: Path,
) -> None:
    dataset = _SlowDenormFieldDataset(n_cases=4, sleep_denorm=0.05, sleep_item=0.015)
    trainer = SimpleNamespace(model=_IdentityModel(), config={"batch_size": 2})
    context = RunContext(
        paths=RunPaths(tmp_path / "run"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    outcome = evaluate_fields(
        trainer,
        dataset,
        context,
        labels=("A", "B"),
        coordinate_names=("z",),
        cases=2,
        batch_size=2,
        extra_metrics=lambda *_args: (time.sleep(0.04) or {"diag": 1.0}),
    )

    # 2 batches * 2 denorm calls * 0.05s + 4 * 0.015s item reads + 0.04s extra_metrics >= 0.30s
    assert outcome.metadata["evaluation_seconds"] >= 0.25
    assert outcome.metadata["inference_scope"] == "model_forward"
    assert outcome.metadata["inference_batch_size"] == 2
    assert outcome.inference_seconds < 0.05
    assert outcome.inference_seconds < outcome.metadata["evaluation_seconds"]

    # When batch_size is omitted, evaluate_fields uses fixed DEFAULT_EVALUATION_BATCH_SIZE (16)
    default_outcome = evaluate_fields(
        trainer,
        _SlowDenormFieldDataset(n_cases=4, sleep_denorm=0.0, sleep_item=0.0),
        context,
        labels=("A", "B"),
        coordinate_names=("z",),
        cases=1,
    )
    assert default_outcome.metadata["inference_batch_size"] == 16


def test_evaluate_deeponet_uses_forward_only_timer_and_records_evaluation_seconds(
    tmp_path: Path,
) -> None:
    class _SlowDataset(Dataset):
        def __len__(self) -> int:
            return 3

        def __getitem__(self, index: int) -> dict[str, Any]:
            time.sleep(0.02)
            return {
                "target": torch.ones(4, 2, dtype=torch.float32),
                "coordinate": np.linspace(0.0, 1.0, 4, dtype=np.float32),
                "labels": ("T", "X_0"),
            }

    class _SlowNormalizer(ZScoreNormalizer):
        def denormalize_flattened(self, x: torch.Tensor, mode: str) -> torch.Tensor:
            time.sleep(0.05)
            return super().denormalize_flattened(x, mode)

    class _StubDeepONetTrainer:
        def __init__(self) -> None:
            self._last_predict_forward_seconds: float | None = 999.0

        def predict(self, data: Any, context: RunContext) -> torch.Tensor:
            del context
            time.sleep(0.05)  # Simulate DataLoader I/O overhead outside forward pass
            self._last_predict_forward_seconds = 0.0025
            return torch.ones(len(data), 4, 2, dtype=torch.float32)

    normalizer = _SlowNormalizer(
        stats={
            "mean": {"T": 0.0, "X_0": 0.0},
            "std": {"T": 1.0, "X_0": 1.0},
            "mean_delta": {"T": 0.0, "X_0": 0.0},
            "std_delta": {"T": 1.0, "X_0": 1.0},
        },
        variable_field_order=("T", "X_0"),
    )
    context = RunContext(
        paths=RunPaths(tmp_path / "deeponet_run"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    outcome = evaluate_deeponet(
        _StubDeepONetTrainer(),
        _SlowDataset(),
        context,
        normalizer=normalizer,
        reconstruction_cases=2,
    )

    assert outcome.inference_seconds == pytest.approx(0.0025)
    assert outcome.metadata["predict_wall_seconds"] >= 0.045
    assert outcome.metadata["evaluation_seconds"] >= 0.15
    assert outcome.metadata["inference_scope"] == "model_forward"


def test_operator_trainer_predict_tracks_forward_seconds_separately_from_loader(
    tmp_path: Path,
) -> None:
    dataset = _SlowDenormFieldDataset(n_cases=4, sleep_denorm=0.0, sleep_item=0.03)
    trainer = OperatorTrainer(
        lambda cfg: _IdentityModel(),
        config={"epochs": 1, "batch_size": 2, "learning_rate": 1e-3},
        batch_adapter=lambda raw, device, dtype: (
            raw["x"].to(device=device, dtype=dtype),
            raw["y"].to(device=device, dtype=dtype),
            raw,
        ),
    )
    trainer.model = _IdentityModel()
    context = RunContext(
        paths=RunPaths(tmp_path / "op_run"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    started = time.perf_counter()
    predicted = trainer.predict(dataset, context)
    wall = time.perf_counter() - started
    assert predicted.shape == (4, 2, 8)
    assert wall >= 0.10
    assert trainer._last_predict_forward_seconds is not None
    assert trainer._last_predict_forward_seconds < 0.04
    torch.testing.assert_close(trainer.predict(dataset, context, batch_size=np.int64(3)), predicted)


def test_run_operator_persists_preprocessing_timings_flat_and_multiseed(
    tmp_path: Path,
) -> None:
    from contextlib import contextmanager

    class _TinyDataset(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            return {"x": torch.ones(2, 4), "y": torch.ones(2, 4), "z": torch.linspace(0, 1, 4)}

    class _StubTrainer:
        def __init__(self, config: dict[str, Any]) -> None:
            self.config = dict(config)
            self.model = _IdentityModel()

        def fit(self, train: Any, valid: Any, context: RunContext) -> TrainingOutcome:
            del train, valid
            ckpt = context.paths.checkpoint(".pt")
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"w": torch.tensor(1.0)}, ckpt)
            return TrainingOutcome(
                history=(MetricEvent(1, "val", "relative_l2", 0.1),),
                best_epoch=1,
                timings={"final_training_seconds": 1.25},
                checkpoint=ckpt,
                metadata={"n_params": 10},
            )

        def predict(self, data: Any, context: RunContext) -> torch.Tensor:
            del context
            return torch.ones(len(data), 2, 4)

        def save_checkpoint(self, path: str | Path) -> Path:
            p = Path(path)
            p.write_bytes(b"ckpt")
            return p

        def load_checkpoint(self, path: str | Path, context: RunContext) -> None:
            del path, context

        def resolved_config(self) -> dict[str, Any]:
            return dict(self.config)

        def reported_metrics(self) -> frozenset[str]:
            return frozenset({"best_valid_relative_l2"})

    @contextmanager
    def _open_split(split: str, cache: bool):
        del split, cache
        yield _TinyDataset()

    def _eval(_trainer: Any, _data: Any, _context: RunContext) -> EvaluationOutcome:
        return EvaluationOutcome(
            metrics={"relative_l2": 0.1},
            reconstructions={"case_ids": np.array([0]), "prediction": np.zeros((1, 2, 4))},
            inference_seconds=0.02,
            metadata={"evaluation_seconds": 0.09},
        )

    for split_name in ("train", "valid", "test"):
        (tmp_path / f"toy_{split_name}.h5").write_bytes(b"h5")
    problem = OperatorProblem(
        problem_id="toy",
        protocol="toy-v1",
        data_dir=tmp_path,
        runs_root=tmp_path / "runs",
        ray_dir=tmp_path / "ray",
        project_root=tmp_path,
        fields=("A",),
        channels=("A",),
        units={"A": "-"},
        coordinates=("z",),
        fingerprint=lambda _d, split: f"sha256:{split}",
        tune_epochs=1,
        samples=1,
    )
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"batch_size": 2, "epochs": 1}) + "\n", encoding="utf-8")

    # 1. Flat single-seed run
    flat_args = SimpleNamespace(
        tune=False,
        train=True,
        train_config=str(cfg_path),
        plot_cases=1,
        seeds=None,
        tune_seed=None,
        runs_root=tmp_path / "runs",
        run_id="flat-prep",
        device="cpu",
        num_workers=0,
        data_cache="off",
        cache_data=False,
        cpus_per_trial=1.0,
        gpus_per_trial=0.0,
        concurrent_trials=1,
        time_budget=None,
        data_dir=tmp_path,
        epochs=1,
        tune_epochs=1,
        samples=1,
        max_cases=None,
    )
    prep_timings = {"normalizer_seconds": 0.4, "pod_seconds": 1.6}
    flat_ctx = run_operator(
        flat_args,
        problem,
        OperatorExperiment(
            model_id="pod_deeponet",
            open_split=_open_split,
            make_trainer=lambda cfg, _ctx: _StubTrainer(cfg),
            search_space={},
            evaluate=_eval,
            tune_metric="best_valid_relative_l2",
        ),
        prep_timings=prep_timings,
    )
    flat_manifest = json.loads(flat_ctx.paths.manifest.read_text(encoding="utf-8"))
    assert flat_manifest["timings"]["preprocessing_seconds"] == pytest.approx(2.0)
    assert flat_manifest["timings"]["evaluation_seconds"] == pytest.approx(0.09)
    assert flat_manifest["timings"]["inference_seconds"] == pytest.approx(0.02)
    assert flat_manifest["provenance"]["preprocessing_timings"] == pytest.approx(prep_timings)
    assert offline_cost_seconds(flat_manifest["timings"]) == pytest.approx(3.25)

    # 2. Multi-seed run: one-time preprocessing_seconds is NOT multiplied by len(seeds)
    seed_args = SimpleNamespace(**{**vars(flat_args), "run_id": "seed-prep", "seeds": [1, 2]})
    seed_ctx = run_operator(
        seed_args,
        problem,
        OperatorExperiment(
            model_id="pod_deeponet",
            open_split=_open_split,
            make_trainer=lambda cfg, _ctx: _StubTrainer(cfg),
            search_space={},
            evaluate=_eval,
            tune_metric="best_valid_relative_l2",
        ),
        prep_timings=prep_timings,
    )
    parent_manifest = json.loads(seed_ctx.paths.manifest.read_text(encoding="utf-8"))
    assert parent_manifest["timings"]["preprocessing_seconds"] == pytest.approx(2.0)
    assert parent_manifest["timings"]["final_training_seconds"] == pytest.approx(2.5)
    assert parent_manifest["timings"]["inference_seconds"] == pytest.approx(0.04)
    assert parent_manifest["timings"]["evaluation_seconds"] == pytest.approx(0.18)


def test_offline_cost_seconds_validation() -> None:
    from chem_operator.experiments import (
        DeepONetTrainer,
        build_manifest,
        validate_manifest,
    )
    from chem_operator.models import DeepONetTrainingConfig

    assert offline_cost_seconds(
        {
            "data_generation_seconds": 10.0,
            "preprocessing_seconds": 2.5,
            "tuning_seconds": 20.0,
            "final_training_seconds": 5.0,
        }
    ) == pytest.approx(37.5)
    assert offline_cost_seconds({"tuning_seconds": 3.0, "final_training_seconds": None}) == pytest.approx(3.0)
    with pytest.raises(ArtifactValidationError):
        offline_cost_seconds({"preprocessing_seconds": -1.0})
    with pytest.raises(ArtifactValidationError):
        offline_cost_seconds({"preprocessing_seconds": float("nan")})
    with pytest.raises(ArtifactValidationError):
        offline_cost_seconds({"preprocessing_seconds": True})  # type: ignore[dict-item]

    # validate_manifest validates OPTIONAL_TIMINGS when present
    ctx = RunContext(
        paths=RunPaths(Path("/tmp/unused-timing-manifest")),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    manifest = build_manifest(
        ctx,
        problem_id="toy",
        model_id="fno",
        benchmark_protocol_id="toy-v1",
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
        fields=("u",),
        channels=("u",),
        units={"u": "-"},
        coordinates=("x",),
        selected_test_case_ids=(0,),
        parameter_count=10,
        tuning_budget={"samples": 1, "epochs": 1},
        timings={
            "data_generation_seconds": 1.0,
            "preprocessing_seconds": 0.5,
            "tuning_seconds": 2.0,
            "final_training_seconds": 3.0,
            "inference_seconds": 0.1,
            "evaluation_seconds": 0.4,
        },
    )
    validate_manifest(manifest)
    for bad in (-0.1, float("nan"), float("inf"), True):
        bad_manifest = {**manifest, "timings": {**manifest["timings"], "evaluation_seconds": bad}}
        with pytest.raises(ArtifactValidationError):
            validate_manifest(bad_manifest)
        bad_prep = {**manifest, "timings": {**manifest["timings"], "preprocessing_seconds": bad}}
        with pytest.raises(ArtifactValidationError):
            validate_manifest(bad_prep)

    # Confirm DeepONetTrainer / DeepONetTrainingConfig import cleanly
    assert DeepONetTrainer is not None and DeepONetTrainingConfig is not None


def test_uninstrumented_predict_fallback_reports_predict_wall_scope(tmp_path: Path) -> None:
    """When a predict callback does not expose forward-only timing, scope must be predict_wall."""
    dataset = _SlowDenormFieldDataset(n_cases=4, sleep_denorm=0.0, sleep_item=0.0)
    trainer = SimpleNamespace(model=_IdentityModel(), config={"batch_size": 2})
    context = RunContext(
        paths=RunPaths(tmp_path / "fallback_fields"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    def _slow_uninstrumented_predict(tr: Any, ds: Any, ctx: RunContext) -> torch.Tensor:
        del tr, ctx
        time.sleep(0.05)
        return torch.ones(len(ds), 2, 8, dtype=torch.float32)

    outcome = evaluate_fields(
        trainer,
        dataset,
        context,
        labels=("A", "B"),
        coordinate_names=("z",),
        cases=2,
        predict=_slow_uninstrumented_predict,
        batch_size=4,
    )
    assert outcome.metadata["inference_scope"] == "predict_wall"
    assert outcome.metadata["inference_batch_size"] is None
    assert outcome.inference_seconds >= 0.045
    assert outcome.metadata["predict_wall_seconds"] == pytest.approx(outcome.inference_seconds)

    # Bool _last_predict_forward_seconds must also be rejected and fall back to predict_wall.
    class _BoolTrainer:
        _last_predict_forward_seconds = True

        def predict(self, ds: Any, ctx: RunContext) -> torch.Tensor:
            del ctx
            time.sleep(0.03)
            self._last_predict_forward_seconds = True
            return torch.ones(len(ds), 4, 2, dtype=torch.float32)

    class _FastDeepONetData(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> dict[str, Any]:
            del index
            return {
                "target": torch.ones(4, 2, dtype=torch.float32),
                "coordinate": np.linspace(0.0, 1.0, 4, dtype=np.float32),
                "labels": ("T", "X_0"),
            }

    norm = ZScoreNormalizer(
        stats={
            "mean": {"T": 0.0, "X_0": 0.0},
            "std": {"T": 1.0, "X_0": 1.0},
            "mean_delta": {"T": 0.0, "X_0": 0.0},
            "std_delta": {"T": 1.0, "X_0": 1.0},
        },
        variable_field_order=("T", "X_0"),
    )
    don_outcome = evaluate_deeponet(
        _BoolTrainer(),
        _FastDeepONetData(),
        context,
        normalizer=norm,
        reconstruction_cases=1,
        batch_size=8,
    )
    assert don_outcome.metadata["inference_scope"] == "predict_wall"
    assert don_outcome.metadata["inference_batch_size"] is None
    assert don_outcome.inference_seconds >= 0.025


def test_deeponet_trainer_predict_isolates_forward_seconds_and_honors_batch_size(
    tmp_path: Path,
) -> None:
    """Real DeepONetTrainer.predict isolates forward timing from slow DataLoader reads."""
    from chem_operator.experiments import DeepONetTrainer
    from chem_operator.models import DeepONetTrainingConfig

    class _SlowDeepONetDataset(Dataset):
        format = "cartesian_product"

        def __init__(self, n_cases: int = 6, sleep_s: float = 0.02) -> None:
            self.n_cases = n_cases
            self.sleep_s = sleep_s

        def __len__(self) -> int:
            return self.n_cases

        def __getitem__(self, index: int) -> dict[str, Any]:
            if self.sleep_s > 0.0:
                time.sleep(self.sleep_s)
            return {
                "branch": torch.tensor([float(index + 1), 0.5], dtype=torch.float32),
                "trunk": torch.linspace(0.0, 1.0, 4, dtype=torch.float32).unsqueeze(-1),
                "target": torch.ones(4, 2, dtype=torch.float32),
                "coordinate": np.linspace(0.0, 1.0, 4, dtype=np.float32),
                "labels": ("T", "X_0"),
            }

    cfg = DeepONetTrainingConfig(
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        weight_decay=0.0,
        loss="relative_l2",
        width=8,
        latent_width=4,
        branch_hidden_layers=1,
        trunk_hidden_layers=1,
        activation="gelu",
        seed=0,
    )
    trainer = DeepONetTrainer(cfg)
    ctx = RunContext(
        paths=RunPaths(tmp_path / "real_don"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    fast_ds = _SlowDeepONetDataset(n_cases=6, sleep_s=0.0)
    trainer.fit(fast_ds, fast_ds, ctx)

    slow_ds = _SlowDeepONetDataset(n_cases=6, sleep_s=0.025)
    t0 = time.perf_counter()
    preds = trainer.predict(slow_ds, ctx, batch_size=np.int64(3))
    wall = time.perf_counter() - t0
    assert preds.shape == (6, 4, 2)
    assert wall >= 0.12
    assert trainer._last_predict_forward_seconds is not None
    assert trainer._last_predict_forward_seconds < 0.05


def test_deeponet_training_config_preserves_optional_defaults_and_clamps_epochs() -> None:
    """deeponet_training_config keeps default display_every=10, optional loss/weight_decay, and epoch clamp."""
    from chem_operator._experiments.evaluation import deeponet_training_config

    cfg = deeponet_training_config(
        {
            "epochs": 0,
            "batch_size": 8,
            "learning_rate": 1e-3,
            "width": 32,
            "latent_width": 8,
            "activation": "tanh",
            "seed": 7,
        }
    )
    assert cfg.display_every == 10
    assert cfg.loss == "relative_l2"
    assert cfg.weight_decay == 0.0
    assert cfg.epochs == 1


@pytest.mark.parametrize("error_type", [TypeError, ValueError])
@pytest.mark.parametrize("via_trainer", [False, True])
def test_predict_errors_propagate_without_retry(
    tmp_path: Path, error_type: type[Exception], via_trainer: bool,
) -> None:
    """Both callback and trainer errors propagate on the first call."""
    from chem_operator._experiments.evaluation import (
        call_trainer_predict,
        measure_prediction_forward,
    )

    ctx = RunContext(
        paths=RunPaths(tmp_path / "err_prop"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    calls = 0

    def _failing_predict(*args: Any, batch_size: int | None = None):
        nonlocal calls
        assert batch_size == 4
        calls += 1
        raise error_type("internal prediction bug")

    trainer = SimpleNamespace(predict=_failing_predict)
    predict = call_trainer_predict if via_trainer else _failing_predict
    with pytest.raises(error_type, match="internal prediction bug"):
        measure_prediction_forward(trainer, predict, None, ctx, batch_size=4)
    assert calls == 1


@pytest.mark.parametrize("family", ["deeponet", "operator"])
@pytest.mark.parametrize("batch_size, error_type", [
    (True, TypeError), (1.5, TypeError), ("2", TypeError),
    (0, ValueError), (np.int64(-1), ValueError),
])
def test_trainer_batch_override_validation(
    family: str, batch_size: Any, error_type: type[Exception], tmp_path: Path,
) -> None:
    from chem_operator.experiments import DeepONetTrainer
    from chem_operator.models import DeepONetTrainingConfig

    trainer = (
        DeepONetTrainer(DeepONetTrainingConfig()) if family == "deeponet"
        else OperatorTrainer(lambda config: _IdentityModel(), config={"batch_size": 2})
    )
    context = RunContext(RunPaths(tmp_path), seed=0, dtype=torch.float32, device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="Fit or load"):
        trainer.predict(None, context, batch_size=batch_size)
    trainer.model = _IdentityModel()
    if family == "deeponet":
        trainer.coordinate_scaler = object()  # Validation must precede data/scaler access.
    with pytest.raises(error_type, match="batch_size must be"):
        trainer.predict(None, context, batch_size=batch_size)


def test_bool_batch_and_preprocessing_inputs_rejected() -> None:
    from chem_operator._experiments.evaluation import (
        validate_non_negative_timing,
        validate_positive_batch_size,
    )
    from chem_operator._experiments.operator_workflow import _resolve_preprocessing_timings

    with pytest.raises(TypeError):
        validate_positive_batch_size(True)
    with pytest.raises(TypeError):
        validate_non_negative_timing(True, "preprocessing_seconds")
    with pytest.raises(TypeError):
        _resolve_preprocessing_timings(True, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _resolve_preprocessing_timings(None, {"normalizer_seconds": True})  # type: ignore[dict-item]


def test_multi_seed_run_operator_records_preprocessing_only_on_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-seed run_operator persists shared preprocessing_seconds on parent only, not children."""
    from chem_operator._experiments.operator_workflow import (
        OperatorExperiment,
        OperatorProblem,
        run_operator,
    )
    from chem_operator.experiments import parse_operator_args

    class _ToyDataset(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, Any]:
            del idx
            return {
                "x": torch.ones(2, 4, dtype=torch.float32),
                "y": torch.ones(2, 4, dtype=torch.float32),
                "z": torch.linspace(0.0, 1.0, 4, dtype=torch.float32),
            }

        def denormalize_output(self, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

    class _StubTrainer:
        def __init__(self, config: dict[str, Any]) -> None:
            self.config = dict(config)
            self.model = _IdentityModel()

        def fit(self, train: Any, valid: Any, context: RunContext):
            del train, valid
            ckpt = context.paths.checkpoint(".pt")
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"w": torch.tensor(1.0)}, ckpt)
            from chem_operator.experiments import MetricEvent, TrainingOutcome

            return TrainingOutcome(
                history=(MetricEvent(1, "val", "relative_l2", 0.1),),
                best_epoch=1,
                timings={"final_training_seconds": 0.2},
                checkpoint=ckpt,
                metadata={"n_params": 4},
            )

        def resolved_config(self) -> dict[str, Any]:
            return dict(self.config)

        def reported_metrics(self) -> frozenset[str]:
            return frozenset({"best_valid_relative_l2"})

    from contextlib import nullcontext

    for split_name in ("train", "valid", "test"):
        (tmp_path / f"toy_{split_name}.h5").write_bytes(b"h5")
    problem = OperatorProblem(
        problem_id="toy",
        fields=("A", "B"),
        units={"A": "-", "B": "-"},
        coordinates=("z",),
        protocol="operator-cartesian-v1",
        tune_epochs=1,
        samples=1,
        project_root=tmp_path,
        data_dir=tmp_path,
        runs_root=tmp_path / "runs",
        ray_dir=tmp_path / "ray",
    )
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"batch_size": 2, "epochs": 1}), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "toy.py",
            "--no-tune",
            "--train-config",
            str(cfg_path),
            "--seeds",
            "1",
            "2",
            "--device",
            "cpu",
            "--run-id",
            "prep_parent_only",
            "--data-cache",
            "off",
        ],
    )
    args = parse_operator_args(problem)
    exp = OperatorExperiment(
        model_id="toy_fno",
        open_split=lambda split, cache: nullcontext(_ToyDataset()),
        make_trainer=lambda cfg, ctx: _StubTrainer(cfg),
        search_space={"batch_size": 2},
        evaluate=lambda tr, ds, ctx: evaluate_fields(
            tr, ds, ctx, labels=("A", "B"), coordinate_names=("z",), cases=1
        ),
        tune_metric="best_valid_relative_l2",
    )
    ctx = run_operator(args, problem, exp, prep_timings={"normalizer_seconds": 1.25})
    parent_manifest = json.loads(ctx.paths.manifest.read_text(encoding="utf-8"))
    assert parent_manifest["timings"]["preprocessing_seconds"] == pytest.approx(1.25)
    for seed in (1, 2):
        child_manifest = json.loads(
            ctx.seed_child(seed).paths.manifest.read_text(encoding="utf-8")
        )
        assert child_manifest["timings"].get("preprocessing_seconds") is None


def test_accepts_batch_size_kwarg_rejects_positional_only_parameter(tmp_path: Path) -> None:
    """Positional-only batch_size parameters are not invoked via keyword argument."""
    from chem_operator._experiments.evaluation import (
        accepts_batch_size_kwarg,
        call_trainer_predict,
        measure_prediction_forward,
    )

    def _pos_only_predict(data: Any, context: Any, batch_size: int = 4, /) -> tuple[Any, int]:
        del data, context
        return ("pos_only", batch_size)

    def _kw_only_predict(data: Any, context: Any, *, batch_size: int = 4) -> tuple[Any, int]:
        del data, context
        return ("kw_only", batch_size)

    def _var_kw_predict(data: Any, context: Any, **kwargs: Any) -> dict[str, Any]:
        del data, context
        return dict(kwargs)

    assert accepts_batch_size_kwarg(_pos_only_predict) is False
    assert accepts_batch_size_kwarg(_kw_only_predict) is True
    assert accepts_batch_size_kwarg(_var_kw_predict) is True

    ctx = RunContext(
        paths=RunPaths(tmp_path / "pos_only"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    trainer = SimpleNamespace(predict=_pos_only_predict)
    assert call_trainer_predict(trainer, "data", ctx, batch_size=8) == ("pos_only", 4)

    def _pos_only_callback(
        tr: Any, data: Any, context: Any, batch_size: int = 4, /
    ) -> tuple[Any, int]:
        del tr, data, context
        return ("cb_pos_only", batch_size)

    pred, _inf_s, _wall_s, scope = measure_prediction_forward(
        SimpleNamespace(), _pos_only_callback, "data", ctx, batch_size=8
    )
    assert pred == ("cb_pos_only", 4)
    assert scope == "predict_wall"

