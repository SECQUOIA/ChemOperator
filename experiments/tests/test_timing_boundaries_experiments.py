"""Experiment-level regression tests for standardized timing boundaries (Issue #48)."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import RunContext, RunPaths, parse_operator_args
from chem_operator.normalization import ZScoreNormalizer
from chem_operator.sampling import Constant
from experiments.cstr.dataset_generator import CSTRSim
from experiments.pfr.dataset_generator import PFRChainOfReactorsSim, PFRLagrangianParticleSim
from experiments.pfr_heat import common as pfr_heat_common
from experiments.pfr_heat import deeponet_fno as pfr_heat_deeponet_fno
from experiments.pfr_heat import fno as pfr_heat_fno
from experiments.pfr_heat.common import EVALUATION_BATCH_SIZE, PFR_OUTPUTS, WALL_OUTPUTS
from experiments.pfr_heat.dataset_generator import PFRHeatSim
from experiments.pipe_flow.dataset_generator import HagenPoiseuillePipeFlowSim
from experiments.pipe_flow_transient.common import evaluate_rollout_run
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)
from experiments.q2d.dataset_generator import CMRSim
from experiments.q2d.fno import build_cost_model


def _make_pfr_heat_normalizers() -> tuple[ZScoreNormalizer, ZScoreNormalizer]:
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
    return pfr, wall


class _StubPFRHeatDataset(Dataset):
    def __init__(self, n_cases: int = 20, n_z: int = 6, n_r: int = 4) -> None:
        self.n_cases = n_cases
        self.n_z = n_z
        self.n_r = n_r

    def __len__(self) -> int:
        return self.n_cases

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        del index
        return {
            "pfr_x": torch.ones(4, self.n_z),
            "pfr_branch": torch.ones(4),
            "pfr_y": torch.ones(4, self.n_z),
            "wall_conditions": torch.ones(3, self.n_z, self.n_r),
            "wall_y": torch.ones(1, self.n_z, self.n_r),
            "z": torch.linspace(0.0, 1.0, self.n_z),
            "r": torch.linspace(1.0, 2.0, self.n_r),
        }


def test_pfr_heat_evaluators_use_fixed_eval_batch_size_and_exclude_diagnostics(
    tmp_path: Path,
) -> None:
    pfr, wall = _make_pfr_heat_normalizers()
    dataset = _StubPFRHeatDataset(n_cases=20)
    context = RunContext(
        paths=RunPaths(tmp_path / "pfr_heat_eval"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    seen_fno_batches: list[int] = []
    seen_fno_training_flags: list[bool] = []

    class _StubCoupledFNO(nn.Module):
        def forward(self, pfr_x: torch.Tensor, wall_conditions: torch.Tensor) -> dict[str, torch.Tensor]:
            seen_fno_batches.append(int(pfr_x.shape[0]))
            seen_fno_training_flags.append(bool(self.training))
            return {"pfr": pfr_x, "wall": wall_conditions[:, :1]}

    fno_model = _StubCoupledFNO().train()
    fno_trainer = SimpleNamespace(
        model=fno_model,
        config={"batch_size": 10},  # Intentionally differs from EVALUATION_BATCH_SIZE
        evaluate_losses=lambda *_a: (time.sleep(0.08) or {"data_loss": 0.0, "species_loss": 0.0}),
    )
    fno_outcome = pfr_heat_fno.evaluate_run(fno_trainer, dataset, context, pfr, wall, cases=2)
    expected_batches = [EVALUATION_BATCH_SIZE] * (20 // EVALUATION_BATCH_SIZE)
    if 20 % EVALUATION_BATCH_SIZE:
        expected_batches.append(20 % EVALUATION_BATCH_SIZE)
    assert seen_fno_batches == expected_batches
    assert seen_fno_training_flags == [False] * len(expected_batches)
    assert fno_outcome.metadata["inference_batch_size"] == EVALUATION_BATCH_SIZE
    assert fno_outcome.metadata["evaluation_seconds"] >= 0.075
    assert fno_outcome.inference_seconds < 0.04

    seen_hybrid_batches: list[int] = []
    seen_hybrid_training_flags: list[bool] = []

    class _StubCoupledHybrid(nn.Module):
        def forward(
            self,
            pfr_branch: torch.Tensor,
            z: torch.Tensor,
            wall_conditions: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            del z
            seen_hybrid_batches.append(int(pfr_branch.shape[0]))
            seen_hybrid_training_flags.append(bool(self.training))
            return {
                "pfr": torch.ones(pfr_branch.shape[0], 4, wall_conditions.shape[2]),
                "wall": wall_conditions[:, :1],
            }

    hybrid_model = _StubCoupledHybrid().train()
    hybrid_trainer = SimpleNamespace(
        model=hybrid_model,
        config={"batch_size": 10},
        evaluate_losses=lambda *_a: (time.sleep(0.08) or {"data_loss": 0.0}),
    )
    hybrid_outcome = pfr_heat_deeponet_fno.evaluate_run(
        hybrid_trainer, dataset, context, pfr, wall, cases=2
    )
    assert seen_hybrid_batches == expected_batches
    assert seen_hybrid_training_flags == [False] * len(expected_batches)
    assert hybrid_outcome.metadata["inference_batch_size"] == EVALUATION_BATCH_SIZE
    assert hybrid_outcome.metadata["evaluation_seconds"] >= 0.075
    assert hybrid_outcome.inference_seconds < 0.04


def test_evaluate_rollout_run_batches_trajectories_and_isolates_rollout_timer(
    tmp_path: Path,
) -> None:
    sim = TransientHagenPoiseuillePipeFlowSim(
        parameter_space={
            "radius": Constant(1.0e-3),
            "length": Constant(0.2),
            "pressure_drop": Constant(50.0),
            "dynamic_viscosity": Constant(1.0e-3),
            "density": Constant(1000.0),
            "n_time_points": Constant(5),
            "n_radial_points": Constant(6),
            "max_fourier_number": Constant(0.5),
        },
        series_terms=20,
    )
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    records = gen.generate_split("test", n_cases=4, seed=0)
    gen.save_split("test", records, overwrite=True)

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

    rollout_batch_sizes: list[int] = []

    class _StubRolloutModel(nn.Module):
        def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            rollout_batch_sizes.append(int(branch.shape[0]))
            return branch[:, : x.shape[-1]]

    class _SlowOneStepDataset(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            del index
            time.sleep(0.03)
            return {
                "branch": torch.ones(6 + 5 + 2, dtype=torch.float32),
                "x": torch.linspace(0.0, 1.0, 6, dtype=torch.float32),
                "y": torch.ones(6, dtype=torch.float32),
                "current": torch.ones(6, dtype=torch.float32),
            }

    trainer = SimpleNamespace(
        model=_StubRolloutModel(),
        config={"batch_size": 4},
        evaluate_losses=lambda *_a: (time.sleep(0.06) or {"data_loss": 0.0}),
    )
    context = RunContext(
        paths=RunPaths(tmp_path / "rollout_run"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    outcome = evaluate_rollout_run(
        trainer,
        _SlowOneStepDataset(),
        context,
        normalizer,
        tmp_path,
        n_radial=6,
        cases=2,
        eval_batch_size=4,
    )

    # First call is teacher-forced (batch=2); next 4 rollout steps are batched across all 4 trajectories!
    assert 4 in rollout_batch_sizes
    assert outcome.metadata["inference_scope"] == "recursive_rollout_forward"
    assert outcome.metadata["evaluation_seconds"] >= 0.11
    assert outcome.inference_seconds < 0.04
    assert outcome.metadata["rollout_loop_seconds"] >= outcome.inference_seconds
    assert outcome.metadata["teacher_forced_inference_seconds"] >= 0.0


@pytest.mark.parametrize("target_mode", ["state", "delta"])
def test_evaluate_rollout_run_matches_serial_with_mixed_lengths_and_distinct_params(
    tmp_path: Path, target_mode: str,
) -> None:
    """Batched rollout equals serial rollout across distinct parameters, incomplete batches, and mixed lengths."""
    sim = TransientHagenPoiseuillePipeFlowSim(series_terms=15)
    records = []
    # 5 cases with distinct radii, pressure drops, and mixed step counts (4 and 6)
    configs = [
        (1.0e-3, 40.0, 4),
        (1.2e-3, 60.0, 6),
        (0.9e-3, 55.0, 4),
        (1.4e-3, 35.0, 6),
        (1.1e-3, 70.0, 4),
    ]
    for radius, dp, nt in configs:
        records.append(
            sim.run_case(
                sim.make_case(
                    {
                        "radius": radius,
                        "length": 0.2,
                        "pressure_drop": dp,
                        "dynamic_viscosity": 1.0e-3,
                        "density": 1000.0,
                        "n_time_points": nt,
                        "n_radial_points": 6,
                        "max_fourier_number": 0.5,
                    }
                )
            )
        )
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split("test", records, overwrite=True)

    # Non-identity normalization to catch normalization/denormalization broadcasting bugs
    normalizer = ZScoreNormalizer(
        stats={
            "mean": {
                "velocity": 0.15,
                "radius": 1.1e-3,
                "length": 0.2,
                "dynamic_viscosity": 1.0e-3,
                "pressure_drop": 50.0,
                "density": 1000.0,
            },
            "std": {
                "velocity": 0.25,
                "radius": 2.0e-4,
                "length": 0.05,
                "dynamic_viscosity": 2.0e-4,
                "pressure_drop": 15.0,
                "density": 100.0,
            },
            "mean_delta": {"velocity": 0.0},
            "std_delta": {"velocity": 1.0},
        },
        variable_field_order=("velocity",),
        constant_field_order=("radius", "length", "dynamic_viscosity", "pressure_drop", "density"),
    )

    class _EvolvingRolloutModel(nn.Module):
        """Non-identity model depending on velocity, case constants, time delta, and x."""

        def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            nr = x.shape[-1]
            vel = branch[:, :nr]
            radius_feat = branch[:, nr : nr + 1]
            dp_feat = branch[:, nr + 3 : nr + 4]
            dtau = branch[:, -1:]
            return 0.85 * vel + 0.05 * radius_feat + 0.02 * dp_feat + 0.1 * dtau * (1.0 - x * x)

    class _OneStepData(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            del idx
            return {
                "branch": torch.linspace(-0.5, 0.5, 6 + 5 + 2, dtype=torch.float32),
                "x": torch.linspace(0.0, 1.0, 6, dtype=torch.float32),
                "y": torch.linspace(0.1, 0.6, 6, dtype=torch.float32),
                "current": normalizer.denormalize(
                    torch.linspace(-0.5, 0.5, 13)[:6], "velocity"
                ),
            }

    model = _EvolvingRolloutModel()
    trainer = SimpleNamespace(
        model=model,
        config={"batch_size": 4, "target": target_mode},
        evaluate_losses=lambda *_a: {"data_loss": 0.0},
    )
    ctx = RunContext(
        paths=RunPaths(tmp_path / "equiv_run"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    # Compare serial (eval_batch_size=1) vs. batched with incomplete chunks (eval_batch_size=2)
    serial_out = evaluate_rollout_run(
        trainer, _OneStepData(), ctx, normalizer, tmp_path, n_radial=6, cases=2, eval_batch_size=1
    )
    batched_out = evaluate_rollout_run(
        trainer, _OneStepData(), ctx, normalizer, tmp_path, n_radial=6, cases=2, eval_batch_size=2
    )
    assert batched_out.metrics["relative_l2"] == pytest.approx(serial_out.metrics["relative_l2"], rel=1e-6, abs=1e-7)
    assert batched_out.metrics["rmse"] == pytest.approx(serial_out.metrics["rmse"], rel=1e-6, abs=1e-7)
    assert batched_out.metrics["max_absolute_error"] == pytest.approx(
        serial_out.metrics["max_absolute_error"], rel=1e-6, abs=1e-7
    )
    assert np.array_equal(batched_out.reconstructions["case_ids"], serial_out.reconstructions["case_ids"])
    assert np.allclose(
        batched_out.reconstructions["prediction"],
        serial_out.reconstructions["prediction"],
        rtol=1e-6,
        atol=1e-6,
    )


def test_pfr_heat_controlled_data_vs_physics_inference_and_preload_invariance(
    tmp_path: Path,
) -> None:
    """Real CoupledFNO and CoupledDeepONetFNO forward timings match across data/physics and preload modes."""
    sim = PFRHeatSim()
    base = {
        "inlet_flow_a": 80.0,
        "inlet_concentration_a": 0.075,
        "inlet_temperature": 390.0,
        "outer_temperature": 320.0,
        "volumetric_heat_transfer": 4000.0,
        "wall_aspect_ratio_sq": 0.2,
        "interface_biot": 1.5,
        "inner_radius": 1.0,
        "outer_radius": 2.0,
        "n_axial_points": 17,
        "n_radial_points": 9,
        "tolerance": 1.0e-4,
        "max_nodes": 5000,
    }
    records = [sim.run_case(sim.make_case(dict(base, inlet_flow_a=78.0 + 0.5 * i))) for i in range(4)]
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split("train", records, overwrite=True)
    gen.save_split("test", records, overwrite=True)
    pfr_norm, wall_norm, shape = pfr_heat_common.fit_training_normalizers(tmp_path)

    fno_data_cfg = {
        "pfr_modes": 6, "wall_modes_z": 6, "wall_modes_r": 4,
        "latent_channels": 8, "n_layers": 2, "padding": 2,
        "decoder_layers": 1, "decoder_layer_size": 16,
        "learning_rate": 1e-3, "weight_decay": 0.0, "batch_size": 2,
        "lambda_f": 0.0, "lambda_g": 0.0, "lambda_s": 0.0, "lambda_bc": 0.0,
    }
    fno_phys_cfg = {**fno_data_cfg, "lambda_f": 1e-2, "lambda_g": 1e-2, "lambda_s": 1e-2, "lambda_bc": 1e-2}
    don_data_cfg = {
        "branch_width": 16, "trunk_width": 16, "depth": 2, "latent_width": 8,
        "activation": "gelu", "wall_modes_z": 6, "wall_modes_r": 4,
        "wall_latent_channels": 8, "wall_n_layers": 2, "wall_padding": 2,
        "wall_decoder_layers": 1, "wall_decoder_layer_size": 16,
        "learning_rate": 1e-3, "weight_decay": 0.0, "batch_size": 2,
        "lambda_f": 0.0, "lambda_g": 0.0, "lambda_s": 0.0, "lambda_bc": 0.0,
    }
    don_phys_cfg = {**don_data_cfg, "lambda_f": 1e-2, "lambda_g": 1e-2, "lambda_s": 1e-2, "lambda_bc": 1e-2}

    ctx = RunContext(paths=RunPaths(tmp_path / "pfr_ctrl"), seed=0, dtype=torch.float32, device=torch.device("cpu"))
    raw_cached = pfr_heat_common.raw_dataset(tmp_path, "test", preload=True)
    raw_lazy = pfr_heat_common.raw_dataset(tmp_path, "test", preload=False)
    try:
        ds_cached = pfr_heat_common.CoupledPFRHeatDataset(raw_cached, pfr_norm, wall_norm, shape)
        ds_lazy = pfr_heat_common.CoupledPFRHeatDataset(raw_lazy, pfr_norm, wall_norm, shape)
        for mod, cfg_d, cfg_p in (
            (pfr_heat_fno, fno_data_cfg, fno_phys_cfg),
            (pfr_heat_deeponet_fno, don_data_cfg, don_phys_cfg),
        ):
            tr_d = mod.make_trainer(cfg_d, ctx, pfr_norm, wall_norm, shape, variant="data")
            tr_p = mod.make_trainer(cfg_p, ctx, pfr_norm, wall_norm, shape, variant="physics")
            tr_d.model = mod.model_from_config(cfg_d, pfr_norm, wall_norm, ctx.device)
            tr_p.model = mod.model_from_config(cfg_p, pfr_norm, wall_norm, ctx.device)
            # Identical weights confirm zero architectural or forward-path difference between variants
            tr_p.model.load_state_dict(tr_d.model.state_dict())
            tr_d.evaluate_losses = lambda *_a: {"data_loss": 0.0}
            tr_p.evaluate_losses = lambda *_a: {"data_loss": 0.0}
            out_d = mod.evaluate_run(tr_d, ds_cached, ctx, pfr_norm, wall_norm, cases=2, batch_size=2)
            out_p = mod.evaluate_run(tr_p, ds_lazy, ctx, pfr_norm, wall_norm, cases=2, batch_size=2)
            assert out_d.metadata["inference_scope"] == "model_forward"
            assert out_p.metadata["inference_scope"] == "model_forward"
            assert out_d.metrics["relative_l2"] == pytest.approx(out_p.metrics["relative_l2"], rel=1e-6)
            assert out_p.inference_seconds < out_p.metadata["evaluation_seconds"]
    finally:
        raw_cached.close()
        raw_lazy.close()


def test_q2d_cost_model_includes_preprocessing_seconds(tmp_path: Path) -> None:
    sim = CMRSim()
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    base_rec = sim.run_case(sim.make_case({}))
    base_rec.fields["X"] = base_rec.fields["Y"].copy()
    base_rec.metadata["field_species"]["X"] = list(base_rec.metadata["field_species"]["Y"])
    for split, times in (("train", (10.0, 12.0)), ("valid", (8.0,))):
        recs = []
        for wt in times:
            from copy import deepcopy

            rec = deepcopy(base_rec)
            rec.metadata["wall_time"] = wt
            recs.append(rec)
        gen.save_split(split, recs, overwrite=True)

    frame = pd.DataFrame(
        [
            {
                "n_z": 10,
                "n_r": 5,
                "mesh_points": 50,
                "case_index": 0,
                "case_wall_time_s": 20.0,
                "solver_wall_time_s": float("nan"),
                "fno_wall_time_s": 0.1,
                "normalized_relative_l2": 0.01,
            }
        ]
    )
    costs = build_cost_model(
        frame,
        (10, 5),
        ray_tuning_seconds=50.0,
        final_training_seconds=20.0,
        preprocessing_seconds=10.0,
        data_dir=tmp_path,
    )
    # data_generation_seconds = 30.0 + prep 10.0 + tune 50.0 + train 20.0 = 110.0
    assert costs["preprocessing_seconds"] == pytest.approx(10.0)
    assert costs["offline_seconds"] == pytest.approx(110.0)
    assert costs["definitions"]["reference_timing_scope"] == "end_to_end_wrapper"
    assert "t_ref_reconciliation" in costs["definitions"]
    assert costs["mean_case_wall_time_s"] == pytest.approx(10.0)
    assert costs["median_case_wall_time_s"] == pytest.approx(10.0)
    assert costs["solver_data_generation_seconds"] is None
    assert costs["solver_only_offline_seconds"] is None
    assert costs["resolutions"][0]["numerical_case_seconds"] == pytest.approx(20.0)
    assert costs["resolutions"][0]["solver_only_numerical_seconds"] is None
    assert costs["resolutions"][0]["solver_only_break_even_evaluations"] is None
    assert costs["resolutions"][0]["break_even_evaluations"] == pytest.approx(110.0 / (20.0 - 0.1))
    assert "T_prep" in costs["definitions"]["fno_total"]

    # When solver_wall_time IS recorded on every train/valid and benchmark record,
    # parallel solver-only break-even metrics are emitted on a consistent solver-only boundary.
    solver_dir = tmp_path / "solver_timed"
    gen_s = SimulationDatasetGenerator(sim, solver_dir, seed=0)
    for split, pairs in (("train", ((10.0, 7.0), (12.0, 8.0))), ("valid", ((8.0, 5.0),))):
        recs = []
        for wt, swt in pairs:
            from copy import deepcopy

            rec = deepcopy(base_rec)
            rec.metadata["wall_time"] = wt
            rec.metadata["solver_wall_time"] = swt
            recs.append(rec)
        gen_s.save_split(split, recs, overwrite=True)
    frame_solver = frame.copy()
    frame_solver["solver_wall_time_s"] = 15.0
    costs_solver = build_cost_model(
        frame_solver,
        (10, 5),
        ray_tuning_seconds=50.0,
        final_training_seconds=20.0,
        preprocessing_seconds=10.0,
        data_dir=solver_dir,
    )
    assert costs_solver["solver_data_generation_seconds"] == pytest.approx(20.0)
    assert costs_solver["solver_only_offline_seconds"] == pytest.approx(100.0)
    assert costs_solver["resolutions"][0]["solver_only_numerical_seconds"] == pytest.approx(15.0)
    assert costs_solver["resolutions"][0]["solver_only_break_even_evaluations"] == pytest.approx(
        100.0 / (15.0 - 0.1)
    )


def test_simulators_record_harmonized_solver_and_case_wall_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # PFR Lagrangian & Chain
    pfr_lag = PFRLagrangianParticleSim()
    rec_lag = pfr_lag.run_case(
        pfr_lag.make_case(
            {
                "T0": 1000.0,
                "P0": 101325.0,
                "phi": 1.0,
                "ar_o2_ratio": 3.76,
                "u0": 1.0,
                "length": 0.01,
                "area": 1.0e-4,
                "n_steps": 5,
            }
        )
    )
    assert 0.0 <= rec_lag.metadata["solver_wall_time"] <= rec_lag.metadata["wall_time"]
    assert rec_lag.metadata["wall_time_scope"] == "end_to_end_case"
    assert rec_lag.metadata["solver_wall_time_scope"] == "solver_integration"

    pfr_chain = PFRChainOfReactorsSim()
    rec_chain = pfr_chain.run_case(
        pfr_chain.make_case(
            {
                "T0": 1000.0,
                "P0": 101325.0,
                "phi": 1.0,
                "ar_o2_ratio": 3.76,
                "u0": 1.0,
                "length": 0.01,
                "area": 1.0e-4,
                "n_steps": 3,
                "pressure_controller_K": 1.0e-5,
                "max_time_step": 1.0e-3,
            }
        )
    )
    assert 0.0 <= rec_chain.metadata["solver_wall_time"] <= rec_chain.metadata["wall_time"]
    assert rec_chain.metadata["wall_time_scope"] == "end_to_end_case"

    # Pipe flow (steady & transient)
    pipe_sim = HagenPoiseuillePipeFlowSim()
    rec_pipe = pipe_sim.run_case(
        pipe_sim.make_case(
            {
                "radius": 1.0e-3,
                "length": 0.2,
                "pressure_drop": 50.0,
                "dynamic_viscosity": 1.0e-3,
                "density": 1000.0,
                "n_radial_points": 8,
            }
        )
    )
    assert 0.0 <= rec_pipe.metadata["solver_wall_time"] <= rec_pipe.metadata["wall_time"]
    assert rec_pipe.metadata["solver_wall_time_scope"] == "analytical_evaluation"

    trans_sim = TransientHagenPoiseuillePipeFlowSim(series_terms=15)
    rec_trans = trans_sim.run_case(
        trans_sim.make_case(
            {
                "radius": 1.0e-3,
                "length": 0.2,
                "pressure_drop": 50.0,
                "dynamic_viscosity": 1.0e-3,
                "density": 1000.0,
                "n_time_points": 5,
                "n_radial_points": 6,
                "max_fourier_number": 0.5,
            }
        )
    )
    assert 0.0 <= rec_trans.metadata["solver_wall_time"] <= rec_trans.metadata["wall_time"]

    # PFR heat
    pfr_heat_sim = PFRHeatSim()
    rec_heat = pfr_heat_sim.run_case(
        pfr_heat_sim.make_case(
            {
                "inlet_flow_a": 80.0,
                "inlet_concentration_a": 0.075,
                "inlet_temperature": 390.0,
                "outer_temperature": 320.0,
                "volumetric_heat_transfer": 4000.0,
                "wall_aspect_ratio_sq": 0.2,
                "interface_biot": 1.5,
                "inner_radius": 1.0,
                "outer_radius": 2.0,
                "n_axial_points": 9,
                "n_radial_points": 7,
                "tolerance": 1.0e-4,
                "max_nodes": 5000,
            }
        )
    )
    assert 0.0 <= rec_heat.metadata["solver_wall_time"] <= rec_heat.metadata["wall_time"]

    # CSTR non-isothermal simulator
    cstr_sim = CSTRSim()
    rec_cstr = cstr_sim.run_case(
        cstr_sim.make_case(
            {
                "phi": 1.0,
                "reactive_fraction": 0.05,
                "T0": 925.0,
                "P0": 101325.0,
                "reactor_volume": 1.0e-3,
                "residence_time": 1.0,
                "pressure_controller_K": 1.0e-6,
                "solve_energy": True,
                "ambient_temperature": 300.0,
                "wall_area": 1.0e-2,
                "heat_transfer_coefficient": 10.0,
                "t_final": 0.1,
                "dt": 0.05,
                "adaptive": False,
            }
        )
    )
    assert 0.0 <= rec_cstr.metadata["solver_wall_time"] <= rec_cstr.metadata["wall_time"]
    assert rec_cstr.metadata["wall_time_scope"] == "end_to_end_case"
    assert rec_cstr.metadata["solver_wall_time_scope"] == "solver_integration"

    # Q2D non-subprocess tutorial reference fallback emits harmonized scope metadata
    q2d_ref = CMRSim().run_case(CMRSim().make_case({}))
    assert q2d_ref.metadata["wall_time_scope"] == "tutorial_reference"
    assert q2d_ref.metadata["solver_wall_time"] is None
    assert q2d_ref.metadata["solver_wall_time_scope"] == "unavailable"

    # Q2D wrapper with mocked subprocess
    import subprocess
    from experiments.q2d import dataset_generator as q2d_dg

    def _fake_run(cmd, cwd, **_kwargs):
        del cmd
        time.sleep(0.02)
        (Path(cwd) / "q2d_grid_case.csv").write_text(
            "axial_index,radial_index,region,z,r,pressure,velocity_axial,gas_temperature,X_CH4\n"
            "0,0,lumen,0.0,0.0,1e6,0.5,1200.0,0.25\n"
            "1,0,lumen,0.01,0.0,1e6,0.5,1200.0,0.20\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=["fake"], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(q2d_dg.subprocess, "run", _fake_run)
    q2d_sim = CMRSim(solver_command=["fake-solver"], work_root=tmp_path)
    rec_q2d = q2d_sim.run_case(q2d_sim.make_case({}))
    assert 0.015 <= rec_q2d.metadata["solver_wall_time"] <= rec_q2d.metadata["wall_time"]
    assert rec_q2d.metadata["wall_time_scope"] == "end_to_end_wrapper"
    assert rec_q2d.metadata["solver_wall_time_scope"] == "solver_subprocess"


def test_evaluators_reject_bool_and_float_batch_size_and_q2d_legacy_predict_metadata(
    tmp_path: Path,
) -> None:
    """Evaluators reject bool/float batch_size before coercion, and legacy Q2D predict logs None."""
    from experiments.cstr import fno as cstr_fno
    from experiments.packed_bed_1d import fno as pb_fno
    from experiments.pfr import fno as pfr_fno
    from experiments.pipe_flow import physics_deeponet as pipe_phys
    from experiments.q2d import common as q2d_common

    ctx = RunContext(
        paths=RunPaths(tmp_path / "eval_validation"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    dummy_trainer = SimpleNamespace(model=nn.Linear(1, 1), config={"batch_size": 4})
    for fn in (cstr_fno.evaluate, pb_fno.evaluate, pfr_fno.evaluate):
        for bad_bs in (True, 2.9):
            with pytest.raises(TypeError):
                fn(dummy_trainer, None, ctx, batch_size=bad_bs)  # type: ignore[arg-type]

    pfr_norm, wall_norm = _make_pfr_heat_normalizers()
    dataset = _StubPFRHeatDataset(n_cases=2)
    for bad_bs in (True, 2.9):
        with pytest.raises(TypeError):
            pfr_heat_fno.evaluate_run(
                dummy_trainer, dataset, ctx, pfr_norm, wall_norm, batch_size=bad_bs  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            pfr_heat_deeponet_fno.evaluate_run(
                dummy_trainer, dataset, ctx, pfr_norm, wall_norm, batch_size=bad_bs  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            pipe_phys.evaluate_run(
                dummy_trainer, dataset, ctx, SimpleNamespace(), batch_size=bad_bs  # type: ignore[arg-type]
            )

    # Legacy 2-arg trainer.predict passed to evaluate_q2d_deeponet must record inference_batch_size=None
    class _StubQ2DDeepONetAdapter(Dataset):
        labels = ("T", "P")

        def __init__(self) -> None:
            self.case_coordinates = [
                {"z": torch.linspace(0.0, 1.0, 2), "r": torch.linspace(0.0, 1.0, 2)}
                for _ in range(2)
            ]

        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, Any]:
            del idx
            return {"target": torch.ones(4, 2, dtype=torch.float32)}

        def field_output(self, values: torch.Tensor) -> torch.Tensor:
            return values.movedim(-1, -2).reshape(*values.shape[:-2], 2, 2, 2)

        def denormalize_output(self, output: torch.Tensor) -> torch.Tensor:
            return output

    class _LegacyTwoArgTrainer:
        config = {"batch_size": 4}

        def predict(self, data: Any, context: RunContext) -> torch.Tensor:
            del context
            return torch.ones(len(data), 4, 2, dtype=torch.float32)

    outcome = q2d_common.evaluate_q2d_deeponet(
        _LegacyTwoArgTrainer(),  # type: ignore[arg-type]
        _StubQ2DDeepONetAdapter(),  # type: ignore[arg-type]
        ctx,
        cases=1,
    )
    assert outcome.metadata["inference_batch_size"] is None


def test_multi_seed_q2d_save_benchmarks_includes_shared_preprocessing_and_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-seed Q2D preserves parent-only preprocessing ownership while populating per-seed cost_model.json."""
    import json
    from contextlib import nullcontext
    from chem_operator.experiments import MetricEvent, TrainingOutcome
    from experiments.q2d import common as q2d_common
    from experiments.q2d import fno as q2d_fno

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for split_name in ("train", "valid", "test"):
        (data_dir / f"{q2d_common.PROBLEM_ID}_{split_name}.h5").write_bytes(b"h5")

    # Seed a schema-valid completed tuned source run so --no-tune --train-config carries known ray_tuning_seconds
    from chem_operator.experiments import ExperimentRunner, ExperimentSpec

    source_ctx = RunContext.create(
        tmp_path / "source_runs",
        problem=q2d_common.PROBLEM_ID,
        model="fno",
        run_id="tuned_source",
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    source_run = source_ctx.paths.run_dir
    source_spec = ExperimentSpec(
        problem_id=q2d_common.PROBLEM_ID,
        model_id="fno",
        benchmark_protocol_id=q2d_common.PROBLEM.protocol,
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
        fields=q2d_common.OUTPUT_LABELS,
        channels=q2d_common.OUTPUT_LABELS,
        units=q2d_common.PROBLEM.units,
        coordinates=q2d_common.COORDINATE_NAMES,
        selected_test_case_ids=(0,),
        tuning_budget={"samples": 1, "epochs": 1},
    )
    source_runner = ExperimentRunner(source_ctx, source_spec)
    source_runner.start()
    source_runner.artifacts.write_best_config({"batch_size": 2, "epochs": 1})
    source_runner.artifacts.write_tuning_trials(())
    source_runner.artifacts.write_history((MetricEvent(1, "val", "data_loss", 0.1),))
    source_runner.artifacts.write_metrics({"relative_l2": 0.1})
    source_runner.artifacts.write_reconstructions(case_ids=np.array([0]))
    torch.save({"w": torch.tensor(1.0)}, source_ctx.paths.checkpoint(".pt"))
    source_runner.artifacts.mark_completed(
        timings={
            "data_generation_seconds": 0.0,
            "tuning_seconds": 3.5,
            "final_training_seconds": 0.0,
            "inference_seconds": 0.0,
        }
    )

    norm_sleep_s = 0.025

    def _fake_fit_normalizer(_path: Path, _max_cases: int | None):
        time.sleep(norm_sleep_s)
        return SimpleNamespace(), (1.0, 0.1), (4, 3)

    class _StubQ2DFieldDataset(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, Any]:
            del idx
            return {
                "x": torch.ones(2, 4, 3, dtype=torch.float32),
                "y": torch.ones(len(q2d_common.OUTPUT_LABELS), 4, 3, dtype=torch.float32),
                "z": torch.linspace(0.0, 1.0, 4, dtype=torch.float32),
                "r": torch.linspace(0.0, 0.1, 3, dtype=torch.float32),
            }

        def denormalize_output(self, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        def physical_item(self, idx: int) -> dict[str, Any]:
            item = self[idx]
            return {**item, "metadata": {}}

    class _StubModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.ones(
                x.shape[0], len(q2d_common.OUTPUT_LABELS), x.shape[2], x.shape[3], dtype=x.dtype
            )

    class _StubQ2DTrainer:
        def __init__(self, config: dict[str, Any]) -> None:
            self.config = dict(config)
            self.model = _StubModel()

        def fit(self, train: Any, valid: Any, context: RunContext) -> TrainingOutcome:
            del train, valid
            ckpt = context.paths.checkpoint(".pt")
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"w": torch.tensor(1.0)}, ckpt)
            return TrainingOutcome(
                history=(MetricEvent(1, "val", "data_loss", 0.05),),
                best_epoch=1,
                timings={"final_training_seconds": 1.25},
                checkpoint=ckpt,
                metadata={"n_params": 8},
            )

        def resolved_config(self) -> dict[str, Any]:
            return dict(self.config)

        def reported_metrics(self) -> frozenset[str]:
            return frozenset({"best_valid_data_loss"})

    monkeypatch.setattr(q2d_common, "fit_normalizer", _fake_fit_normalizer)
    monkeypatch.setattr(
        q2d_common,
        "reader_split",
        lambda *_a, **_kw: nullcontext(_StubQ2DFieldDataset()),
    )
    monkeypatch.setattr(
        q2d_common,
        "make_trainer",
        lambda _mf, cfg, _ctx, _norm, _geom, _shape: _StubQ2DTrainer(cfg),
    )

    mesh_path = data_dir / "q2d_cmr_4x3.h5"
    mesh_path.write_bytes(b"mesh")
    mesh_item = q2d_common.MeshFile(path=mesh_path, n_z=4, n_r=3)
    monkeypatch.setattr(q2d_fno, "discover_mesh_files", lambda _dd: [mesh_item])
    monkeypatch.setattr(
        q2d_fno,
        "benchmark_meshes",
        lambda *_a, **_kw: pd.DataFrame(
            [
                {
                    "dataset_file": mesh_path.name,
                    "case_index": 0,
                    "n_z": 4,
                    "n_r": 3,
                    "mesh_points": 12,
                    "case_wall_time_s": 10.0,
                    "solver_wall_time_s": 9.0,
                    "fno_wall_time_s": 0.1,
                    "normalized_relative_l2": 0.01,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        q2d_fno,
        "dataset_generation_costs",
        lambda _dd: {
            "train_data_generation_seconds": 3.0,
            "train_data_cases": 2,
            "valid_data_generation_seconds": 2.0,
            "valid_data_cases": 2,
            "data_generation_seconds": 5.0,
            "data_generation_cases": 4,
            "mean_case_wall_time_s": 1.25,
            "median_case_wall_time_s": 1.25,
            "solver_data_generation_seconds": 4.5,
            "mean_solver_wall_time_s": 1.125,
        },
    )
    monkeypatch.setattr(
        q2d_fno,
        "find_superresolution_pair",
        lambda *_a, **_kw: (mesh_item, 0, mesh_item, 0),
    )
    monkeypatch.setattr(
        q2d_fno,
        "make_adapter",
        lambda *_a, **_kw: (SimpleNamespace(close=lambda: None), _StubQ2DFieldDataset()),
    )
    monkeypatch.setattr(
        q2d_fno,
        "complete_fno_evaluation",
        lambda _m, _x, _d, shape, *, device: torch.ones(
            len(q2d_common.OUTPUT_LABELS), *shape, dtype=torch.float32
        ),
    )

    problem = q2d_common.OperatorProblem(
        problem_id=q2d_common.PROBLEM_ID,
        fields=q2d_common.OUTPUT_LABELS,
        units=q2d_common.PROBLEM.units,
        coordinates=q2d_common.COORDINATE_NAMES,
        protocol=q2d_common.PROBLEM.protocol,
        tune_epochs=1,
        samples=1,
        project_root=tmp_path,
        data_dir=data_dir,
        runs_root=tmp_path / "runs",
        ray_dir=tmp_path / "ray",
    )
    monkeypatch.setattr(q2d_common, "PROBLEM", problem)
    monkeypatch.setattr(
        "sys.argv",
        [
            "fno.py",
            "--no-tune",
            "--train-config",
            str(source_run),
            "--seeds",
            "1",
            "2",
            "--device",
            "cpu",
            "--run-id",
            "q2d_multiseed_prep",
            "--data-cache",
            "off",
        ],
    )
    args = parse_operator_args(q2d_common.PROBLEM)
    q2d_common.run_model(
        args,
        "fno",
        lambda cfg, device: _StubModel(),
        {"batch_size": 2},
        after_run=q2d_fno.save_benchmarks,
    )

    parent_dir = problem.runs_root / q2d_common.PROBLEM_ID / "fno" / "q2d_multiseed_prep"
    parent_manifest = json.loads((parent_dir / "manifest.json").read_text(encoding="utf-8"))
    shared_prep = parent_manifest["timings"]["preprocessing_seconds"]
    assert shared_prep >= norm_sleep_s * 0.8

    for seed in (1, 2):
        seed_dir = parent_dir / "seeds" / str(seed)
        child_manifest = json.loads((seed_dir / "manifest.json").read_text(encoding="utf-8"))
        assert child_manifest["timings"].get("preprocessing_seconds") is None
        cost_model = json.loads((seed_dir / "cost_model.json").read_text(encoding="utf-8"))
        assert cost_model["preprocessing_seconds"] == pytest.approx(shared_prep)
        assert cost_model["ray_tuning_seconds"] == pytest.approx(3.5)
        expected_offline = 5.0 + shared_prep + 3.5 + 1.25
        assert cost_model["offline_seconds"] == pytest.approx(expected_offline)
        expected_break_even = expected_offline / (10.0 - 0.1)
        assert cost_model["resolutions"][0]["break_even_evaluations"] == pytest.approx(
            expected_break_even
        )



@pytest.mark.parametrize("module_name, pod_calls", [
    ("field_physics_deeponet", 0),
    ("field_physics_pod_deeponet", 1),
    ("rollout_physics_fno", 0),
    ("rollout_physics_pod_deeponet", 2),
])
def test_transient_physics_entry_points_record_all_preprocessing(
    module_name, pod_calls, monkeypatch, tmp_path,
):
    """Each variant receives one normalizer cost and every basis fitted before tuning."""
    import importlib
    from contextlib import nullcontext

    module = importlib.import_module(f"experiments.pipe_flow_transient.{module_name}")
    args = SimpleNamespace(data_dir=tmp_path, train_cases=2, max_cases=None,
                           variants=("data", "physics"), plot_cases=1)
    monkeypatch.setattr(module, "parse_operator_args", lambda *a, **kw: args)
    elapsed = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: elapsed[0])

    def fit_normalizer(*a):
        elapsed[0] += 2.0
        return object()

    targets = []
    def fit_pod(*a, **kw):
        targets.append(kw.get("target", "state"))
        elapsed[0] += 3.0
        return SimpleNamespace(n_components=2, cumulative_explained_variance=0.999)

    monkeypatch.setattr(module, "fit_normalizer", fit_normalizer)
    monkeypatch.setattr(module, "search_space", lambda *a: {})
    if module_name.startswith("field"):
        class FieldData:
            dataset = None

            def __getitem__(self, index):
                return {"y": torch.zeros(1, 5, 8)}

        monkeypatch.setattr(module, "open_field_split", lambda *a, **kw: nullcontext(FieldData()))
        monkeypatch.setattr(module, "dataset_pde_name", lambda *a: "TransientHagenPoiseuille")
        monkeypatch.setattr(module, "adapter_radial_spacing", lambda *a: 0.1)
        monkeypatch.setattr(module, "field_split_factory", lambda *a: (lambda *args: None))
        if pod_calls:
            monkeypatch.setattr(module, "fit_field_pod", fit_pod)
    else:
        monkeypatch.setattr(module, "rollout_grid", lambda *a: ("TransientHagenPoiseuille", 8, 0.1))
        monkeypatch.setattr(module, "rollout_split_factory", lambda *a: (lambda *args: None))
        if pod_calls:
            monkeypatch.setattr(module, "fit_rollout_pod", fit_pod)
    recorded = []
    monkeypatch.setattr(module, "run_operator", lambda *a, **kw: recorded.append(kw.get("prep_timings")))
    module.main()
    expected = {"normalizer_seconds": 2.0}
    if pod_calls:
        expected["pod_seconds"] = 3.0 * pod_calls
    assert recorded == [expected, expected]
    assert len(targets) == pod_calls
    if pod_calls == 2:
        assert set(targets) == {"state", "delta"}
