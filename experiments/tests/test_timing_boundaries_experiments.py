"""Experiment-level regression tests for standardized timing boundaries (Issue #48)."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import RunContext, RunPaths
from chem_operator.normalization import ZScoreNormalizer
from chem_operator.sampling import Constant
from experiments.pfr.dataset_generator import PFRChainOfReactorsSim, PFRLagrangianParticleSim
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
                "solver_wall_time_s": 20.0,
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
    assert costs["resolutions"][0]["break_even_evaluations"] == pytest.approx(110.0 / (20.0 - 0.1))
    assert "T_prep" in costs["definitions"]["fno_total"]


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
