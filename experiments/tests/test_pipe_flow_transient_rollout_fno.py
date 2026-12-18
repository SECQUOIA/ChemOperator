"""Neuraloperator FNO for one-step transient pipe-flow rollouts."""

from __future__ import annotations

import itertools
import math
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
from experiments.pipe_flow_transient.common import (
    evaluate_rollout_run,
    fit_rollout_normalizer,
    open_rollout_split,
)
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)
from experiments.pipe_flow_transient.rollout_fno import (
    RolloutFNO,
    RolloutFNOTrainer,
    search_space,
)
from torch.utils.data import DataLoader

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import RunContext
from chem_operator.sampling import Constant, Uniform


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("transient_rollout_fno")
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
    generator = SimulationDatasetGenerator(simulator, directory, seed=31)
    generator.save_splits(generator.generate_splits(n_cases=10))
    return directory


def config():
    return {
        "modes": 4,
        "hidden_channels": 8,
        "n_layers": 2,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "batch_size": 2,
        "epochs": 1,
    }


def test_every_searched_architecture_builds_and_runs():
    """Each FNO architecture the tuner can sample builds a model that maps a batch."""
    space = search_space()
    sampled = {key: value.sample() if hasattr(value, "sample") else value
               for key, value in space.items()}
    architectures = [space[key].categories for key in ("modes", "hidden_channels", "n_layers")]
    for modes, hidden_channels, n_layers in itertools.product(*architectures):
        model = RolloutFNO({**sampled, "modes": modes, "hidden_channels": hidden_channels,
                            "n_layers": n_layers}, 8)
        assert model(torch.zeros(2, 15), torch.zeros(2, 8)).shape == (2, 8)


def test_forward_maps_branch_features_to_next_profile(data_dir):
    normalizer = fit_rollout_normalizer(data_dir)
    with open_rollout_split(data_dir, "train", normalizer, 8) as data:
        sample = data[0]
        assert sample["branch"].shape == (15,)
        assert sample["x"].shape == sample["y"].shape == (8,)
        batch = next(iter(DataLoader(data, batch_size=2)))
        model = RolloutFNO(config(), 8)
        prediction = model(batch["branch"], batch["x"])
        assert prediction.shape == (2, 8)
        prediction.square().mean().backward()
        with pytest.raises(ValueError, match="resolution"):
            model(batch["branch"][:, :-1], batch["x"])


def test_training_checkpoint_and_recursive_evaluation(data_dir, tmp_path):
    normalizer = fit_rollout_normalizer(data_dir)
    splits = ExitStack()
    train = splits.enter_context(open_rollout_split(data_dir, "train", normalizer, 8))
    valid = splits.enter_context(open_rollout_split(data_dir, "valid", normalizer, 8))
    test = splits.enter_context(open_rollout_split(data_dir, "test", normalizer, 8))
    context = RunContext.create(
        tmp_path, problem="pipe_flow_transient", model="rollout_fno",
        run_id="smoke", seed=42,
    )
    try:
        trainer = RolloutFNOTrainer(config(), normalizer, 8)
        outcome = trainer.fit(train, valid, context)
        assert outcome.metadata["checkpoint_reload_verified"]
        payload = torch.load(outcome.checkpoint, weights_only=True)
        assert payload["metadata"]["model_id"] == "rollout_fno"

        restored = RolloutFNOTrainer.from_checkpoint(outcome.checkpoint, context)
        torch.testing.assert_close(restored.predict(valid, context), trainer.predict(valid, context))

        evaluation = evaluate_rollout_run(
            trainer, test, context, normalizer, data_dir, 8, cases=1, max_cases=1
        )
        assert all(math.isfinite(value) for value in evaluation.metrics.values())
        assert "one_step_relative_l2" in evaluation.metrics
        assert "relative_l2" in evaluation.metrics
        assert evaluation.reconstructions["prediction"].shape == (1, 1, 8, 8)
    finally:
        splits.close()
