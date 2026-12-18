"""Generator wall times, rollout and pfr_heat inference timing, and the Q2D cost model's shared costs."""

from __future__ import annotations

import importlib
import subprocess
import time
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from experiments.cmr import dataset_generator as q2d_generator
from experiments.cmr.fno import offline_timings
from experiments.cstr.dataset_generator import CSTRSim
from experiments.pfr.dataset_generator import (
    PFRChainOfReactorsSim,
    PFRLagrangianParticleSim,
)
from experiments.pfr_heat import deeponet_fno as pfr_heat_deeponet_fno
from experiments.pfr_heat import fno as pfr_heat_fno
from experiments.pfr_heat.common import EVALUATION_BATCH_SIZE, PFR_OUTPUTS, WALL_OUTPUTS
from experiments.pfr_heat.dataset_generator import PFRHeatSim
from experiments.pipe_flow import physics_data as steady_pipe
from experiments.pipe_flow.dataset_generator import HagenPoiseuillePipeFlowSim
from experiments.pipe_flow_transient import common as transient
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)
from torch import nn
from torch.utils.data import Dataset

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import (
    ExperimentRunner,
    ExperimentSpec,
    RunContext,
    RunPaths,
)
from chem_operator.normalization import ZScoreNormalizer
from chem_operator.sampling import Constant

# perf_counter readings in order: case start, solver start, solver end, case end.
TICKS = (0.0, 2.0, 5.0, 10.0)

PFR_CASE = {"T0": 1000.0, "P0": 101325.0, "phi": 1.0, "ar_o2_ratio": 3.76, "u0": 1.0,
            "length": 0.01, "area": 1.0e-4}
PIPE_CASE = {"radius": 1.0e-3, "length": 0.2, "pressure_drop": 50.0, "dynamic_viscosity": 1.0e-3,
             "density": 1000.0}
PFR_HEAT_CASE = {"inlet_flow_a": 80.0, "inlet_concentration_a": 0.075, "inlet_temperature": 390.0,
                 "outer_temperature": 320.0, "volumetric_heat_transfer": 4000.0,
                 "wall_aspect_ratio_sq": 0.2, "interface_biot": 1.5, "inner_radius": 1.0,
                 "outer_radius": 2.0, "n_axial_points": 9, "n_radial_points": 7, "tolerance": 1.0e-4,
                 "max_nodes": 5000}
CSTR_CASE = {"phi": 1.0, "reactive_fraction": 0.05, "T0": 925.0, "P0": 101325.0, "reactor_volume": 1.0e-3,
             "residence_time": 1.0, "pressure_controller_K": 1.0e-6, "solve_energy": True,
             "ambient_temperature": 300.0, "wall_area": 1.0e-2, "heat_transfer_coefficient": 10.0,
             "t_final": 0.1, "dt": 0.05, "adaptive": False}


def tick_clock(monkeypatch, suite: str) -> None:
    module = importlib.import_module(f"experiments.{suite}.dataset_generator")
    ticks = cycle(TICKS)
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))


@pytest.mark.parametrize("suite, simulator, params", [
    ("pfr", PFRLagrangianParticleSim, {**PFR_CASE, "n_steps": 5}),
    ("pfr", PFRChainOfReactorsSim,
     {**PFR_CASE, "n_steps": 3, "pressure_controller_K": 1.0e-5, "max_time_step": 1.0e-3}),
    ("pipe_flow", HagenPoiseuillePipeFlowSim, {**PIPE_CASE, "n_radial_points": 8}),
    ("pipe_flow_transient", lambda: TransientHagenPoiseuillePipeFlowSim(series_terms=15),
     {**PIPE_CASE, "n_time_points": 5, "n_radial_points": 6, "max_fourier_number": 0.5}),
    ("pfr_heat", PFRHeatSim, PFR_HEAT_CASE),
    ("cstr", CSTRSim, CSTR_CASE),
])
def test_simulators_keep_wall_time_as_solver_time_and_add_case_time(monkeypatch, suite, simulator, params):
    tick_clock(monkeypatch, suite)
    sim = simulator()
    metadata = sim.run_case(sim.make_case(params)).metadata
    assert metadata["wall_time"] == metadata["solver_wall_time"] == 3.0
    assert metadata["case_wall_time"] == 10.0


def test_q2d_keeps_wall_time_end_to_end_and_adds_subprocess_time(monkeypatch, tmp_path):
    tick_clock(monkeypatch, "cmr")
    tutorial = q2d_generator.CMRSim().run_case(q2d_generator.CMRSim().make_case({})).metadata
    assert "solver_wall_time" not in tutorial

    def solver(command, cwd, **kwargs):
        (Path(cwd) / "q2d_grid_case.csv").write_text(
            "axial_index,radial_index,region,z,r,pressure,velocity_axial,gas_temperature,X_CH4\n"
            "0,0,lumen,0.0,0.0,1e6,0.5,1200.0,0.25\n"
            "1,0,lumen,0.01,0.0,1e6,0.5,1200.0,0.20\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=command, returncode=0, stdout="", stderr="")

    tick_clock(monkeypatch, "cmr")
    monkeypatch.setattr(q2d_generator.subprocess, "run", solver)
    sim = q2d_generator.CMRSim(solver_command=["solver"], work_root=tmp_path)
    metadata = sim.run_case(sim.make_case({})).metadata
    assert metadata["wall_time"] == metadata["case_wall_time"] == 10.0
    assert metadata["solver_wall_time"] == 3.0


class CountingTimer:
    """Stands in for ``ForwardTimer``, counting each model call it times as one second."""

    def __init__(self, device) -> None:
        self.seconds = 0.0

    def __call__(self, forward, *args):
        self.seconds += 1.0
        return forward(*args)


def cpu_context(tmp_path: Path) -> RunContext:
    return RunContext(paths=RunPaths(tmp_path / "run"), seed=0, dtype=torch.float32, device=torch.device("cpu"))


def identity_normalizer(variables, constants=()) -> ZScoreNormalizer:
    names = (*variables, *constants)
    return ZScoreNormalizer(
        stats={"mean": dict.fromkeys(names, 0.0), "std": dict.fromkeys(names, 1.0),
               "mean_delta": dict.fromkeys(variables, 0.0), "std_delta": dict.fromkeys(variables, 1.0)},
        variable_field_order=variables,
        constant_field_order=constants,
    )


def test_steady_profile_timing_excludes_residual_calculations(tmp_path, monkeypatch):
    # The real timer: a model call takes 0.05 s and a residual 0.5 s, so the
    # recorded time shows which calls were timed.
    calls = []

    def residuals(*args):
        calls.append("residual")
        time.sleep(0.5)
        return {"shared_pde_residual_mse_v2": torch.tensor(0.25)}

    monkeypatch.setattr(steady_pipe, "steady_pipe_shared_residuals", residuals)

    class Model(nn.Module):
        def forward(self, x):
            calls.append("model")
            time.sleep(0.05)
            return torch.zeros(x.shape[0], 1, x.shape[-1])

    cases = steady_pipe.PipeData(
        branch=torch.ones(1, 4), coordinates=torch.linspace(0, 1, 4)[None, :, None], radius=torch.ones(1, 1),
        viscosity=torch.ones(1, 1), pressure_gradient=-torch.ones(1, 1), target=torch.ones(1, 4, 1))
    statistics = steady_pipe.Normalization(branch_mean=torch.zeros(4), branch_std=torch.ones(4),
                                           velocity_mean=torch.tensor(0.), velocity_std=torch.tensor(1.))
    trainer = SimpleNamespace(model=Model(), config={"batch_size": 1},
                              evaluate_losses=lambda *args: {"pde_loss": 0.5, "boundary_loss": 0.1})
    outcome = steady_pipe.evaluate_profiles(
        trainer, steady_pipe.PipeProfileDataset(cases, statistics), cpu_context(tmp_path), statistics, cases=1)
    # The timed forward, then the untimed one the residual metrics make, then the residuals.
    assert calls == ["model", "model", "residual", "residual"]
    assert 0.05 <= outcome.inference_seconds < 0.1
    assert outcome.metrics["reference_shared_pde_residual_mse_v2"] == 0.25


def test_rollout_inference_time_covers_recursive_model_calls_only(tmp_path, monkeypatch):
    monkeypatch.setattr(transient, "ForwardTimer", CountingTimer)
    sim = TransientHagenPoiseuillePipeFlowSim(
        parameter_space={"radius": Constant(1.0e-3), "length": Constant(0.2), "pressure_drop": Constant(50.0),
                         "dynamic_viscosity": Constant(1.0e-3), "density": Constant(1000.0),
                         "n_time_points": Constant(5), "n_radial_points": Constant(6),
                         "max_fourier_number": Constant(0.5)},
        series_terms=20,
    )
    generator = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    generator.save_split("test", generator.generate_split("test", n_cases=4, seed=0), overwrite=True)
    normalizer = identity_normalizer(
        ("velocity",), ("radius", "length", "dynamic_viscosity", "pressure_drop", "density"))
    calls = []

    class Model(nn.Module):
        def forward(self, branch, x):
            calls.append(len(branch))
            return branch[:, : x.shape[-1]]

    class OneStepWindows(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return {"branch": torch.ones(13), "x": torch.linspace(0.0, 1.0, 6), "y": torch.ones(6),
                    "current": torch.ones(6)}

    trainer = SimpleNamespace(model=Model(), config={"batch_size": 4},
                              evaluate_losses=lambda *args: {"pde_loss": 0.0})
    outcome = transient.evaluate_rollout_run(trainer, OneStepWindows(), cpu_context(tmp_path), normalizer, tmp_path,
                                   n_radial=6, cases=2)

    # One teacher-forced batch, then four recursive steps over all four test trajectories.
    assert calls == [2, 4, 4, 4, 4]
    assert outcome.inference_seconds == 4.0


class PFRHeatCases(Dataset):
    def __len__(self):
        return 20

    def __getitem__(self, index):
        return {"pfr_x": torch.ones(4, 6), "pfr_branch": torch.ones(4), "pfr_y": torch.ones(4, 6),
                "wall_conditions": torch.ones(3, 6, 4), "wall_y": torch.ones(1, 6, 4),
                "z": torch.linspace(0.0, 1.0, 6), "r": torch.linspace(1.0, 2.0, 4)}


@pytest.mark.parametrize("module", [pfr_heat_fno, pfr_heat_deeponet_fno])
def test_pfr_heat_inference_time_covers_eval_mode_model_calls_at_the_fixed_batch_size(tmp_path, monkeypatch,
                                                                                      module):
    monkeypatch.setattr(module, "ForwardTimer", CountingTimer)
    # These synthetic fields isolate timing; real BVP residuals are covered separately.
    monkeypatch.setattr(module, "evaluate_pfr_heat_reference_residuals",
                        lambda *args, **kwargs: {"reference_shared_pde_residual_mse": 0.25})
    batches = []

    class Model(nn.Module):
        def forward(self, *inputs):
            batches.append((len(inputs[0]), self.training))
            wall = inputs[-1][:, :1]
            return {"pfr": torch.ones(len(wall), 4, wall.shape[2]), "wall": wall}

    trainer = SimpleNamespace(model=Model().train(), config={"batch_size": 10},
                              evaluate_losses=lambda *args: {"data_loss": 0.0})
    outcome = module.evaluate_run(trainer, PFRHeatCases(), cpu_context(tmp_path),
                                  identity_normalizer(PFR_OUTPUTS), identity_normalizer(WALL_OUTPUTS))

    assert batches == [(EVALUATION_BATCH_SIZE, False)] * (20 // EVALUATION_BATCH_SIZE)
    assert outcome.inference_seconds == 20 // EVALUATION_BATCH_SIZE
    assert outcome.metrics["reference_shared_pde_residual_mse"] == 0.25


def test_q2d_seed_member_costs_use_the_parent_tuning_and_preprocessing(tmp_path):
    spec = ExperimentSpec(
        problem_id="q2d_cmr", model_id="fno", benchmark_protocol_id="q2d-v1",
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"}, fields=("T",), channels=("T",),
        units={"T": "K"}, coordinates=("z", "r"), selected_test_case_ids=(0,),
    )
    parent = RunContext.create(tmp_path, problem="q2d_cmr", model="fno", run_id="seeds", seed=0,
                               dtype=torch.float32, device=torch.device("cpu"))
    parent_runner = ExperimentRunner(parent, spec)
    parent_runner.start()
    parent_runner.artifacts.update_manifest(timings={"tuning_seconds": 7.0, "preprocessing_seconds": 2.0})
    member = parent.seed_child(1)
    member_runner = ExperimentRunner(member, spec)
    member_runner.start()
    member_runner.artifacts.update_manifest(timings={"tuning_seconds": 0.0, "final_training_seconds": 1.5})

    timings = offline_timings(member)

    assert timings["tuning_seconds"] == 7.0
    assert timings["preprocessing_seconds"] == 2.0
    assert timings["final_training_seconds"] == 1.5
    assert offline_timings(parent)["tuning_seconds"] == 7.0
