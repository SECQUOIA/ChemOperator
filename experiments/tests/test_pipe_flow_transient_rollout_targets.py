"""State and delta targets for the transient pipe-flow rollout models."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.sampling import Constant, Uniform
from experiments.pipe_flow_transient import (
    rollout_physics_deeponet,
    rollout_physics_fno,
    rollout_physics_pod_deeponet,
)
from experiments.pipe_flow_transient.common import (
    ROLLOUT_TARGETS,
    RolloutTarget,
    evaluate_rollout_run,
    fit_rollout_normalizer,
    fit_rollout_pod,
    open_rollout_split,
    rollout_target,
)
from experiments.pipe_flow_transient.dataset_generator import TransientHagenPoiseuillePipeFlowSim

PDE = "TransientHagenPoiseuille"
SPACING = 1 / 7


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("pipe_flow_rollout_targets")
    simulator = TransientHagenPoiseuillePipeFlowSim(parameter_space={
        "radius": Uniform(0.8e-3, 1.2e-3),
        "length": Constant(1.0),
        "dynamic_viscosity": Uniform(0.9e-3, 1.1e-3),
        "pressure_drop": Uniform(40.0, 80.0),
        "density": Constant(1000.0),
        "n_time_points": Constant(8),
        "n_radial_points": Constant(8),
        "max_fourier_number": Constant(2.0),
    })
    generator = SimulationDatasetGenerator(simulator, directory, seed=21)
    generator.save_splits(generator.generate_splits(n_cases=10))
    return directory


@pytest.fixture(scope="module")
def normalizer(data_dir):
    return fit_rollout_normalizer(data_dir)


def first_batch(data_dir, normalizer):
    with open_rollout_split(data_dir, "train", normalizer, 8) as data:
        return next(iter(DataLoader(data, batch_size=4)))


@pytest.mark.parametrize("mode", ROLLOUT_TARGETS)
def test_encode_then_decode_returns_next_profile(mode, data_dir, normalizer):
    batch = first_batch(data_dir, normalizer)
    target = RolloutTarget(normalizer, mode)
    encoded = target.encode(batch["y"], batch["current"])
    following = normalizer.denormalize(batch["y"], "velocity")
    torch.testing.assert_close(target.decode(encoded, batch["current"]), following)
    if mode == "delta":
        expected = normalizer.delta_normalize(following - batch["current"], "velocity")
        torch.testing.assert_close(encoded, expected)
    else:
        assert encoded is batch["y"]


def test_target_mode_defaults_and_validation(normalizer):
    assert rollout_target({}, normalizer).mode == "state"
    assert rollout_target({"target": "delta"}, normalizer).mode == "delta"
    assert rollout_target(SimpleNamespace(), normalizer).mode == "state"
    with pytest.raises(ValueError, match="Rollout target"):
        RolloutTarget(normalizer, "identity")


class _ConstantChange(nn.Module):
    """Predict the normalized delta of a zero change for every profile."""

    def __init__(self, normalizer):
        super().__init__()
        self.register_buffer("output", normalizer.delta_normalize(torch.zeros(8), "velocity"))

    def forward(self, branch, x):
        return self.output.expand(branch.shape[0], -1)


def test_delta_rollout_adds_the_change_back(data_dir, normalizer):
    trainer = SimpleNamespace(
        model=_ConstantChange(normalizer),
        config={"batch_size": 4, "target": "delta"},
        evaluate_losses=lambda data, context: {},
    )
    context = SimpleNamespace(device=torch.device("cpu"))
    with open_rollout_split(data_dir, "valid", normalizer, 8) as valid:
        evaluation = evaluate_rollout_run(trainer, valid, context, normalizer, data_dir, 8,
                                          cases=1, max_cases=1)
    prediction = torch.as_tensor(evaluation.reconstructions["prediction"][0, 0])
    reference = torch.as_tensor(evaluation.reconstructions["reference"][0, 0])
    # A zero change keeps the initial profile for the whole trajectory.
    torch.testing.assert_close(prediction, reference[:1].expand_as(prediction), atol=1e-6, rtol=0)


@pytest.mark.parametrize("mode", ROLLOUT_TARGETS)
def test_metrics_compare_next_profiles(mode, data_dir, normalizer):
    script = rollout_physics_deeponet
    config = {"branch_width": 16, "trunk_width": 16, "latent_width": 8, "depth": 2,
              "activation": "tanh", "learning_rate": 1e-3, "weight_decay": 0.0,
              "batch_size": 2, "epochs": 1, "physics_weight": 1e-4,
              "constraint_weight": 1e-4, "target": mode}
    trainer = script.make_trainer(config, SimpleNamespace(device=torch.device("cpu")), normalizer, 8,
                                  pde_name=PDE, radial_spacing=SPACING)
    inputs, encoded, batch = trainer.batch_adapter(first_batch(data_dir, normalizer),
                                                   torch.device("cpu"), torch.float32)
    torch.testing.assert_close(encoded, RolloutTarget(normalizer, mode).encode(batch["y"], batch["current"]))
    # A perfect prediction of the encoded target decodes to the reference profile.
    prediction, reference = trainer.metric_adapter(encoded, encoded, batch)
    torch.testing.assert_close(prediction, reference)
    torch.testing.assert_close(reference, normalizer.denormalize(batch["y"], "velocity"))


@pytest.mark.parametrize("script", (rollout_physics_deeponet, rollout_physics_pod_deeponet, rollout_physics_fno))
@pytest.mark.parametrize("variant", ("data", "physics"))
def test_search_spaces_tune_the_target(script, variant):
    assert script.search_space(variant)["target"].categories == list(ROLLOUT_TARGETS)


def test_pod_deeponet_uses_the_basis_for_its_target(data_dir, normalizer):
    script = rollout_physics_pod_deeponet
    pods = {target: fit_rollout_pod(data_dir, normalizer, 8, target=target) for target in ROLLOUT_TARGETS}
    config = {"branch_width": 16, "depth": 2, "activation": "tanh", "learning_rate": 1e-3,
              "weight_decay": 0.0, "batch_size": 2, "epochs": 1, "physics_weight": 1e-4,
              "constraint_weight": 1e-4}
    context = SimpleNamespace(device=torch.device("cpu"))
    for target in ROLLOUT_TARGETS:
        assert script.select_pod(pods, {**config, "target": target}) is pods[target]
        trainer = script.make_trainer({**config, "target": target}, context, normalizer, 8, pods,
                                      pde_name=PDE, radial_spacing=SPACING)
        stored = trainer.checkpoint_metadata["pod"]
        expected = pods[target].state_dict()
        assert stored.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(stored[key], value)
            else:
                assert stored[key] == value
    assert script.select_pod(pods["state"], config) is pods["state"]
    with pytest.raises(ValueError, match="own POD basis"):
        script.select_pod(pods["state"], {**config, "target": "delta"})
