"""Cross-problem regression tests verifying canonical multi-field L2 metrics across evaluators (#47)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import RunContext, RunPaths
from chem_operator.normalization import ZScoreNormalizer
from chem_operator.sampling import Constant
from experiments.cstr import fno as cstr_fno
from experiments.packed_bed_1d import fno as packed_bed_fno
from experiments.pfr import fno as pfr_fno
from experiments.pfr_heat import deeponet_fno as pfr_heat_deeponet_fno
from experiments.pfr_heat import fno as pfr_heat_fno
from experiments.pfr_heat.common import (
    CoupledPFRHeatMetrics,
    PFR_OUTPUTS,
    WALL_OUTPUTS,
    coupled_normalized_relative_l2,
)
from experiments.pipe_flow_transient.common import evaluate_rollout_run
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)


def _assert_canonical_keys(metrics: dict[str, float], labels: tuple[str, ...]) -> None:
    assert "relative_l2" in metrics
    assert "normalized_relative_l2" in metrics
    for label in labels:
        assert f"{label}/relative_l2" in metrics
        assert f"{label}/rmse" in metrics
        assert f"{label}/max_absolute_error" in metrics
        assert f"normalized_relative_l2_{label}" in metrics


class _MultiField1DDataset(Dataset):
    def __init__(self, coord_key: str, labels: tuple[str, ...], scales: tuple[float, ...]) -> None:
        self.coord_key = coord_key
        self.labels = labels
        self.scales = torch.tensor(scales, dtype=torch.float32)

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        del index
        n_c = len(self.labels)
        return {
            "x": torch.ones(n_c, 6, dtype=torch.float32),
            "y": torch.ones(n_c, 6, dtype=torch.float32),
            self.coord_key: torch.linspace(0.0, 1.0, 6, dtype=torch.float32),
        }

    def denormalize_output(self, tensor: torch.Tensor) -> torch.Tensor:
        # Matches CSTR/PFR/PackedBed FNO adapters returning channel-last [batch, grid, channels]
        return tensor.movedim(1, -1) * self.scales.view(1, 1, -1)


def test_cstr_and_pfr_fno_evaluators_emit_all_three_canonical_metric_families(
    tmp_path: Path,
) -> None:
    context = RunContext(
        paths=RunPaths(tmp_path / "fno_1d"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    for module, coord_key, labels in (
        (cstr_fno, "t", ("T", "P", "X_0")),
        (pfr_fno, "z", ("T", "P", "velocity", "X_0")),
        (packed_bed_fno, "z", ("rhou", "P", "T", "X_0")),
    ):
        scales = (1.0e3, 1.0e5, *([1.0] * (len(labels) - 2)))
        dataset = _MultiField1DDataset(coord_key, labels, scales)
        pred_norm = torch.ones(2, len(labels), 6, dtype=torch.float32)
        pred_norm[:, -1, :] = 0.5  # 50% error on small-scale X_0

        trainer = SimpleNamespace(
            model=nn.Identity(),
            config={"batch_size": 2},
            predict=lambda data, ctx, p=pred_norm, *, batch_size=None, timer=None: p,
        )
        outcome = module.evaluate(trainer, dataset, context, reconstruction_cases=1)
        _assert_canonical_keys(outcome.metrics, labels)
        assert outcome.metrics["relative_l2"] < 1.0e-3
        assert outcome.metrics["normalized_relative_l2_X_0"] == pytest.approx(0.5, rel=1.0e-5)
        assert outcome.metrics["X_0/relative_l2"] == pytest.approx(0.5, rel=1.0e-5)


def test_pfr_heat_validation_and_test_normalized_relative_l2_align(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validation coupled_normalized_relative_l2 and CoupledPFRHeatMetrics match exactly."""
    pfr = ZScoreNormalizer(
        stats={
            "mean": {name: 0.0 for name in PFR_OUTPUTS},
            "std": {name: 1.0 for name in PFR_OUTPUTS},
            "mean_delta": {name: 0.0 for name in PFR_OUTPUTS},
            "std_delta": {name: 1.0 for name in PFR_OUTPUTS},
        },
        variable_field_order=PFR_OUTPUTS,
    )
    wall = ZScoreNormalizer(
        stats={
            "mean": {name: 0.0 for name in WALL_OUTPUTS},
            "std": {name: 1.0 for name in WALL_OUTPUTS},
            "mean_delta": {name: 0.0 for name in WALL_OUTPUTS},
            "std_delta": {name: 1.0 for name in WALL_OUTPUTS},
        },
        variable_field_order=WALL_OUTPUTS,
    )

    # Unequal case norms across 2 cases; large 2D wall (n_r = 25) must not drown out 1D PFR!
    n_z, n_r = 6, 25
    pfr_y = torch.stack([torch.ones(4, n_z), torch.ones(4, n_z) * 10.0])
    pfr_pred = pfr_y.clone()
    pfr_pred[0] = 0.0  # 100% error on case 0, 0% on case 1 -> mean PFR norm rel L2 = 0.5
    wall_y = torch.ones(2, 1, n_z, n_r)
    wall_pred = wall_y.clone()  # 0% error on wall -> mean wall norm rel L2 = 0.0

    # Domain-balanced expected score = 0.5 * (0.5 + 0.0) = 0.25, independent of n_r!
    val_metric = float(
        coupled_normalized_relative_l2(
            {"pfr": pfr_pred, "wall": wall_pred},
            {"pfr": pfr_y, "wall": wall_y},
        )
    )
    assert val_metric == pytest.approx(0.25, rel=1.0e-5)

    class _StubDataset(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "pfr_x": torch.ones(4, n_z) * float(idx),
                "pfr_branch": torch.ones(4) * float(idx),
                "pfr_y": pfr_y[idx],
                "wall_conditions": torch.ones(1, n_z, n_r),
                "wall_y": wall_y[idx],
                "z": torch.linspace(0.0, 1.0, n_z),
                "r": torch.linspace(1.0, 2.0, n_r),
            }

    class _StubFNOModel(nn.Module):
        def forward(self, pfr_x: torch.Tensor, wall_conditions: torch.Tensor) -> dict[str, torch.Tensor]:
            del wall_conditions
            idx = pfr_x[:, 0, 0].long()
            return {"pfr": pfr_pred[idx], "wall": wall_pred[idx]}

    class _StubHybridModel(nn.Module):
        def forward(self, pfr_branch: torch.Tensor, z: torch.Tensor, wall_conditions: torch.Tensor) -> dict[str, torch.Tensor]:
            del z, wall_conditions
            idx = pfr_branch[:, 0].long()
            return {"pfr": pfr_pred[idx], "wall": wall_pred[idx]}

    context = RunContext(
        paths=RunPaths(tmp_path / "pfr_heat_align"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    for module, model in (
        (pfr_heat_fno, _StubFNOModel()),
        (pfr_heat_deeponet_fno, _StubHybridModel()),
    ):
        # These synthetic fields isolate metric reduction, without physical constants.
        monkeypatch.setattr(module, "evaluate_pfr_heat_reference_residuals",
                            lambda *args, **kwargs: {})
        trainer = SimpleNamespace(
            model=model,
            config={"batch_size": 2},
            evaluate_losses=lambda *_a: {"domain_balanced_mse_loss": 0.0},
        )
        outcome = module.evaluate_run(trainer, _StubDataset(), context, pfr, wall, cases=1)
        _assert_canonical_keys(outcome.metrics, PFR_OUTPUTS + WALL_OUTPUTS)
        assert outcome.metrics["normalized_relative_l2"] == pytest.approx(val_metric, rel=1.0e-5)
        assert outcome.metrics["pfr_normalized_relative_l2"] == pytest.approx(0.5, rel=1.0e-5)
        assert outcome.metrics["wall_normalized_relative_l2"] == pytest.approx(0.0, abs=1.0e-6)
        assert outcome.metrics["relative_l2"] != pytest.approx(
            outcome.metrics["normalized_relative_l2"]
        )


def test_transient_pipe_rollout_evaluator_emits_canonical_multifield_metrics(
    tmp_path: Path,
) -> None:
    sim = TransientHagenPoiseuillePipeFlowSim(
        parameter_space={
            "radius": Constant(1.0e-3),
            "length": Constant(0.2),
            "pressure_drop": Constant(50.0),
            "dynamic_viscosity": Constant(1.0e-3),
            "density": Constant(1000.0),
            "n_time_points": Constant(4),
            "n_radial_points": Constant(6),
            "max_fourier_number": Constant(0.5),
        },
        series_terms=15,
    )
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split("test", gen.generate_split("test", n_cases=2, seed=0), overwrite=True)

    normalizer = ZScoreNormalizer(
        stats={
            "mean": {
                "velocity": 0.0,
                "radius": 0.0,
                "length": 0.0,
                "dynamic_viscosity": 0.0,
                "pressure_drop": 0.0,
                "density": 0.0,
            },
            "std": {
                "velocity": 1.0,
                "radius": 1.0,
                "length": 1.0,
                "dynamic_viscosity": 1.0,
                "pressure_drop": 1.0,
                "density": 1.0,
            },
            "mean_delta": {"velocity": 0.0},
            "std_delta": {"velocity": 1.0},
        },
        variable_field_order=("velocity",),
        constant_field_order=("radius", "length", "dynamic_viscosity", "pressure_drop", "density"),
    )

    class _StubModel(nn.Module):
        def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return branch[:, : x.shape[-1]]

    class _StubData(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            del idx
            return {
                "branch": torch.ones(6 + 5 + 2, dtype=torch.float32),
                "x": torch.linspace(0.0, 1.0, 6, dtype=torch.float32),
                "y": torch.ones(6, dtype=torch.float32),
                "current": torch.ones(6, dtype=torch.float32),
            }

    trainer = SimpleNamespace(
        model=_StubModel(),
        config={"batch_size": 2},
        evaluate_losses=lambda *_a: {"one_step_mse_loss": 0.0},
    )
    context = RunContext(
        paths=RunPaths(tmp_path / "rollout_eval"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    outcome = evaluate_rollout_run(
        trainer, _StubData(), context, normalizer, tmp_path, n_radial=6, cases=1
    )
    _assert_canonical_keys(outcome.metrics, ("velocity",))
    assert "one_step_relative_l2" in outcome.metrics


def test_coupled_pfr_heat_metrics_update_is_atomic() -> None:
    """Failed wall or cross-domain updates leave all CoupledPFRHeatMetrics state unchanged."""
    acc = CoupledPFRHeatMetrics()
    pfr_ref = torch.ones(2, 4, 6, dtype=torch.float32)
    pfr_pred = pfr_ref * 0.75
    wall_ref = torch.ones(2, 1, 6, 5, dtype=torch.float32)
    wall_pred = wall_ref * 0.5
    acc.update(
        pfr_physical_pred=pfr_pred,
        pfr_physical_ref=pfr_ref,
        wall_physical_pred=wall_pred,
        wall_physical_ref=wall_ref,
        pfr_norm_pred=pfr_pred,
        pfr_norm_ref=pfr_ref,
        wall_norm_pred=wall_pred,
        wall_norm_ref=wall_ref,
    )
    baseline = acc.compute()

    # Non-finite wall tensor must not mutate _pfr or _pooled.
    bad_wall = wall_pred.clone()
    bad_wall[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        acc.update(
            pfr_physical_pred=pfr_pred,
            pfr_physical_ref=pfr_ref,
            wall_physical_pred=bad_wall,
            wall_physical_ref=wall_ref,
            pfr_norm_pred=pfr_pred,
            pfr_norm_ref=pfr_ref,
            wall_norm_pred=wall_pred,
            wall_norm_ref=wall_ref,
        )
    assert acc.compute() == pytest.approx(baseline)

    # Mismatched batch sizes across domains must not mutate _pfr, _wall, or _pooled.
    with pytest.raises(ValueError, match="batch size"):
        acc.update(
            pfr_physical_pred=pfr_pred,
            pfr_physical_ref=pfr_ref,
            wall_physical_pred=wall_pred[:1],
            wall_physical_ref=wall_ref[:1],
            pfr_norm_pred=pfr_pred,
            pfr_norm_ref=pfr_ref,
            wall_norm_pred=wall_pred[:1],
            wall_norm_ref=wall_ref[:1],
        )
    assert acc.compute() == pytest.approx(baseline)
