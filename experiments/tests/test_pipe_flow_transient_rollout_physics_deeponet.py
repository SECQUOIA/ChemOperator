"""Focused rollout and PhysicsNeMo DeepONet checks."""

from __future__ import annotations

import math
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from experiments.pipe_flow_transient import common
from experiments.pipe_flow_transient import rollout_physics_deeponet as script
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)
from torch.utils.data import DataLoader

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import RunContext
from chem_operator.normalization import normalizer_from_state_dict
from chem_operator.plotting import plot_operator_fields
from chem_operator.sampling import Constant, Uniform


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("pipe_flow_deeponet")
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


def config():
    return {
        "branch_width": 16, "trunk_width": 16, "latent_width": 8,
        "depth": 2, "activation": "tanh", "learning_rate": 1e-3,
        "weight_decay": 0.0, "batch_size": 2, "epochs": 1,
        "pde_weight": 1e-4, "boundary_weight": 1e-4,
    }


def test_rollout_windows_and_physics(data_dir):
    normalizer = script.fit_normalizer(data_dir)
    with common.open_rollout_split(data_dir, "train", normalizer, 8) as data:
        raw = data.dataset
        assert raw.task == "rollout"
        sample = data[0]
        assert sample["branch"].shape == (15,)
        assert sample["x"].shape == (8,)
        assert sample["y"].shape == (8,)
        assert sample["physicsnemo_pde"] == "TransientHagenPoiseuille"
        torch.testing.assert_close(normalizer.denormalize(sample["y"], "velocity"), raw[0]["output_fields"]["velocity"][0])
        assert sample["t_next"] > sample["t_now"]

        batch = next(iter(DataLoader(data, batch_size=2)))
        prediction = batch["y"].clone().requires_grad_(True)
        informer = script.make_physics_informer("TransientHagenPoiseuille", 1 / 7, torch.device("cpu"))
        pde, boundary = common.rollout_physics_losses(
            prediction, batch, normalizer, informer,
            pde_name="TransientHagenPoiseuille", radial_spacing=1 / 7,
        )
        assert math.isfinite(float(pde.detach()))
        assert math.isfinite(float(boundary.detach()))
        assert float(boundary.detach()) < 1e-5
        (pde + boundary).backward()
        assert torch.isfinite(prediction.grad).all()


def test_data_mode_skips_training_physics(data_dir, monkeypatch):
    normalizer = script.fit_normalizer(data_dir)
    context = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(common, "rollout_physics_losses", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("physics called")))
    trainer = script.make_trainer(config(), context, normalizer, 8,
                                  pde_name="TransientHagenPoiseuille",
                                  radial_spacing=1 / 7, variant="data")
    assert all(trainer.config[key] == 0.0 for key in common.PHYSICS_WEIGHT_KEYS)
    model = script.model_from_config(config(), 8, torch.device("cpu"))
    model.train()
    prediction = trainer.forward_adapter(model, (torch.zeros(1, 15), torch.linspace(0, 1, 8).unsqueeze(0)), {})
    assert prediction.shape == (1, 8)


def test_tuning_validation_skips_physics(data_dir, monkeypatch):
    normalizer = script.fit_normalizer(data_dir)
    context = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(common, "rollout_physics_losses", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("physics called")))
    trainer = script.make_trainer(config(), context, normalizer, 8,
                                  pde_name="TransientHagenPoiseuille",
                                  radial_spacing=1 / 7, variant="physics")
    assert [t.name for t in trainer.loss_terms if t.physics] == ["pde_loss", "boundary_loss"]
    model = script.model_from_config(config(), 8, torch.device("cpu"))
    model.eval()
    batch = {}
    trainer.forward_adapter(model, (torch.zeros(1, 15), torch.linspace(0, 1, 8).unsqueeze(0)), batch,
                            compute_physics=False)
    assert batch["pde_loss"] == 0.0 and batch["boundary_loss"] == 0.0


@pytest.mark.parametrize("target", common.ROLLOUT_TARGETS)
def test_training_checkpoint_and_recursive_evaluation(target, data_dir, tmp_path):
    settings = {**config(), "target": target}
    normalizer = script.fit_normalizer(data_dir)
    splits = ExitStack()
    train = splits.enter_context(common.open_rollout_split(data_dir, "train", normalizer, 8))
    valid = splits.enter_context(common.open_rollout_split(data_dir, "valid", normalizer, 8))
    context = RunContext.create(tmp_path, problem="pipe_flow_transient", model="rollout_physics_deeponet_physics", run_id="smoke", seed=42)
    try:
        trainer = script.make_trainer(settings, context, normalizer, 8,
                                      pde_name="TransientHagenPoiseuille", radial_spacing=1 / 7)
        outcome = trainer.fit(train, valid, context)
        assert outcome.metadata["checkpoint_reload_verified"]
        evaluation = script.evaluate_run(trainer, valid, context, normalizer, data_dir, 8, cases=1, max_cases=1)
        assert all(math.isfinite(value) for value in evaluation.metrics.values())
        assert evaluation.reconstructions["reference"].shape == (1, 1, 8, 8)
        assert evaluation.reconstructions["prediction"].shape == (1, 1, 8, 8)
        arrays = evaluation.reconstructions
        plot_path = plot_operator_fields(
            tmp_path / "rollout.png", arrays["reference"][0], arrays["prediction"][0],
            arrays["labels"], [arrays["t"][0], arrays["r"][0]], arrays["coordinate_names"],
        )
        assert plot_path.is_file()
        restored_normalizer = normalizer_from_state_dict(torch.load(outcome.checkpoint, weights_only=True)["metadata"]["normalizer"])
        restored = script.make_trainer(settings, context, restored_normalizer, 8,
                                       pde_name="TransientHagenPoiseuille", radial_spacing=1 / 7)
        restored.load_checkpoint(outcome.checkpoint, context)
        torch.testing.assert_close(restored.predict(valid, context), trainer.predict(valid, context))
    finally:
        splits.close()
