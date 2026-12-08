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
        extra_metrics=lambda *_args: (time.sleep(0.04) or {"diag": 1.0}),
    )

    # 2 batches * 2 denorm calls * 0.05s + 4 * 0.015s item reads + 0.04s extra_metrics >= 0.30s
    assert outcome.metadata["evaluation_seconds"] >= 0.25
    assert outcome.metadata["inference_scope"] == "model_forward"
    assert outcome.metadata["inference_batch_size"] == 2
    assert outcome.inference_seconds < 0.05
    assert outcome.inference_seconds < outcome.metadata["evaluation_seconds"]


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
