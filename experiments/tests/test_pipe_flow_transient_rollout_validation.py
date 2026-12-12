"""Recursive full-horizon validation of the transient pipe-flow rollout models."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from experiments.pipe_flow_transient.common import (
    ROLLOUT_ERROR_CAP,
    ROLLOUT_SELECTION_METRIC,
    ROLLOUT_TARGETS,
    RolloutDeepONet,
    RolloutTarget,
    RolloutTrainerBase,
    fit_rollout_normalizer,
    load_rollout_trajectories,
    open_rollout_split,
    recursive_rollout,
    rollout_branch,
    rollout_validation,
)
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)
from torch import nn

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import RunContext
from chem_operator.sampling import Constant, Uniform

N_RADIAL = 8


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("pipe_flow_rollout_validation")
    simulator = TransientHagenPoiseuillePipeFlowSim(parameter_space={
        "radius": Uniform(0.8e-3, 1.2e-3),
        "length": Constant(1.0),
        "dynamic_viscosity": Uniform(0.9e-3, 1.1e-3),
        "pressure_drop": Uniform(40.0, 80.0),
        "density": Constant(1000.0),
        "n_time_points": Constant(8),
        "n_radial_points": Constant(N_RADIAL),
        "max_fourier_number": Constant(2.0),
    })
    generator = SimulationDatasetGenerator(simulator, directory, seed=5)
    generator.save_splits(generator.generate_splits(n_cases=10))
    return directory


@pytest.fixture(scope="module")
def normalizer(data_dir):
    return fit_rollout_normalizer(data_dir)


def serial_rollout(model, target, normalizer, trajectories, row):
    """Roll out one trajectory a step at a time, as a batch of one."""
    constants = trajectories.constants[row]
    times = trajectories.times[row]
    x = (trajectories.r[row] / constants[0]).unsqueeze(0)
    current = trajectories.reference[row, 0]
    profiles = [current]
    for step in range(1, times.numel()):
        branch = rollout_branch(normalizer, current, constants, times[step - 1], times[step])
        current = target.decode(model(branch.unsqueeze(0), x).squeeze(0), current)
        profiles.append(current)
    return torch.stack(profiles)


@pytest.mark.parametrize("mode", ROLLOUT_TARGETS)
def test_batched_rollout_matches_serial_rollout(mode, data_dir, normalizer):
    (trajectories,) = load_rollout_trajectories(data_dir, "train", N_RADIAL)
    assert len(trajectories.positions) > 1
    # The cases differ, so a mix-up between trajectories would show.
    assert torch.unique(trajectories.constants[:, 0]).numel() == len(trajectories.positions)
    torch.manual_seed(0)
    model = RolloutDeepONet({"latent_width": 8, "branch_width": 16, "trunk_width": 16,
                             "depth": 2, "activation": "tanh"}, N_RADIAL).eval()
    target = RolloutTarget(normalizer, mode)
    with torch.no_grad():
        batched = recursive_rollout(model, target, normalizer, trajectories,
                                    torch.device("cpu"), torch.float32)
        serial = torch.stack([serial_rollout(model, target, normalizer, trajectories, row)
                              for row in range(len(trajectories.positions))])
    assert batched.shape == trajectories.reference.shape
    torch.testing.assert_close(batched, serial, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(batched[:, 0], trajectories.reference[:, 0])


class _Amplify(nn.Module):
    """Scale the current normalized profile by 1e6: one step stays finite, a rollout overflows."""

    def __init__(self, n_radial: int):
        super().__init__()
        self.n_radial = n_radial
        self.gain = nn.Parameter(torch.tensor(1.0e6))

    def forward(self, branch, x):
        return self.gain * branch[:, :self.n_radial]


def test_diverging_rollout_scores_the_cap_and_training_keeps_an_epoch(data_dir, normalizer, tmp_path):
    validation = load_rollout_trajectories(data_dir, "valid", N_RADIAL)
    hook = rollout_validation(validation, normalizer, lambda: RolloutTarget(normalizer))
    with torch.no_grad():
        score = hook.compute(_Amplify(N_RADIAL), torch.device("cpu"), torch.float32)
    assert score == {ROLLOUT_SELECTION_METRIC: ROLLOUT_ERROR_CAP}

    trainer = RolloutTrainerBase(
        {"epochs": 2, "batch_size": 4, "learning_rate": 1e-3, "weight_decay": 0.0},
        normalizer, N_RADIAL, model_id="amplify",
        model_builder=lambda config, n_radial: _Amplify(n_radial), validation=validation,
    )
    reports = []
    trainer.reporter = lambda values: reports.append(dict(values))
    context = RunContext.create(tmp_path, problem="pipe_flow_transient", model="amplify",
                                run_id="diverging", seed=3)
    with open_rollout_split(data_dir, "train", normalizer, N_RADIAL) as train, \
            open_rollout_split(data_dir, "valid", normalizer, N_RADIAL) as valid:
        outcome = trainer.fit(train, valid, context)
    assert [report[f"valid_{ROLLOUT_SELECTION_METRIC}"] for report in reports] == [ROLLOUT_ERROR_CAP] * 2
    assert outcome.best_epoch == 1
    assert outcome.checkpoint.is_file()
