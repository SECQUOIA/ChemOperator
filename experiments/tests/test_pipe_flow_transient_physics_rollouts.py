"""PhysicsNeMo POD-DeepONet and FNO rollouts for transient pipe flow."""

from __future__ import annotations

from contextlib import ExitStack
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import RunContext
from chem_operator.models import PODTransform
from chem_operator.normalization import normalizer_from_state_dict
from chem_operator.sampling import Constant, Uniform
from experiments.pipe_flow_transient import rollout_physics_fno, rollout_physics_pod_deeponet
from experiments.pipe_flow_transient.common import fit_rollout_pod
from experiments.pipe_flow_transient.dataset_generator import TransientHagenPoiseuillePipeFlowSim

PDE = "TransientHagenPoiseuille"
SPACING = 1 / 7
COMMON = {"learning_rate": 1e-3, "weight_decay": 0.0, "batch_size": 2, "epochs": 1,
          "physics_weight": 1e-4, "constraint_weight": 1e-4}
SCRIPTS = {
    "pod_deeponet": (rollout_physics_pod_deeponet,
                     {"branch_width": 16, "depth": 2, "activation": "tanh", **COMMON}),
    "fno": (rollout_physics_fno,
            {"modes": 3, "latent_channels": 4, "n_layers": 2, "padding": 2,
             "decoder_layers": 1, "decoder_layer_size": 8, **COMMON}),
}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("pipe_flow_physics_rollouts")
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


def trainer_for(kind, config, context, normalizer, *, pod=None, variant="physics"):
    script, _ = SCRIPTS[kind]
    extra = (pod,) if kind == "pod_deeponet" else ()
    return script.make_trainer(config, context, normalizer, 8, *extra,
                               pde_name=PDE, radial_spacing=SPACING, variant=variant)


@pytest.mark.parametrize("kind", SCRIPTS)
def test_training_checkpoint_and_recursive_evaluation(kind, data_dir, tmp_path):
    script, config = SCRIPTS[kind]
    normalizer = script.fit_normalizer(data_dir)
    pod = fit_rollout_pod(data_dir, normalizer, 8) if kind == "pod_deeponet" else None
    splits = ExitStack()
    train = splits.enter_context(script.open_rollout_split(data_dir, "train", normalizer, 8))
    valid = splits.enter_context(script.open_rollout_split(data_dir, "valid", normalizer, 8))
    context = RunContext.create(tmp_path, problem="pipe_flow_transient",
                                model=script.MODEL_IDS["physics"], run_id="test", seed=42)
    try:
        trainer = trainer_for(kind, config, context, normalizer, pod=pod)
        outcome = trainer.fit(train, valid, context)
        assert outcome.metadata["checkpoint_reload_verified"]
        assert {event.metric for event in outcome.history} >= {"physics_loss", "constraint_loss"}
        evaluation = script.evaluate_run(trainer, valid, context, normalizer, data_dir, 8,
                                         cases=1, max_cases=1)
        assert all(math.isfinite(value) for value in evaluation.metrics.values())
        assert evaluation.reconstructions["prediction"].shape == (1, 1, 8, 8)

        metadata = torch.load(outcome.checkpoint, weights_only=True)["metadata"]
        restored_pod = PODTransform.from_state_dict(metadata["pod"]) if pod is not None else None
        restored = trainer_for(kind, config, context, normalizer_from_state_dict(metadata["normalizer"]),
                               pod=restored_pod)
        restored.load_checkpoint(outcome.checkpoint, context)
        torch.testing.assert_close(restored.predict(valid, context), trainer.predict(valid, context))
    finally:
        splits.close()


@pytest.mark.parametrize("kind", SCRIPTS)
def test_data_variant_skips_training_physics(kind, data_dir, monkeypatch):
    script, config = SCRIPTS[kind]
    normalizer = script.fit_normalizer(data_dir)
    pod = fit_rollout_pod(data_dir, normalizer, 8) if kind == "pod_deeponet" else None
    monkeypatch.setattr(script, "physics_losses",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("physics called")))
    context = SimpleNamespace(device=torch.device("cpu"))
    trainer = trainer_for(kind, config, context, normalizer, pod=pod, variant="data")
    assert all(trainer.config[key] == 0.0 for key in script.PHYSICS_WEIGHT_KEYS)
    model = trainer.model_factory(trainer.config).train()
    batch = {}
    prediction = trainer.forward_adapter(model, (torch.zeros(2, 15), torch.linspace(0, 1, 8).expand(2, 8)), batch)
    assert prediction.shape == (2, 8)
    assert batch["physics_loss"] == 0.0 and batch["constraint_loss"] == 0.0


@pytest.mark.parametrize("kind", SCRIPTS)
def test_main_runs_data_then_physics(kind, monkeypatch, tmp_path):
    script, _ = SCRIPTS[kind]
    monkeypatch.setattr(sys, "argv", [script.__file__, "--data-dir", str(tmp_path)])
    monkeypatch.setattr(script, "fit_normalizer", lambda *_args: object())
    monkeypatch.setattr(script, "rollout_grid", lambda _args: (PDE, 8, SPACING))
    if kind == "pod_deeponet":
        monkeypatch.setattr(script, "fit_rollout_pod", lambda *_args: SimpleNamespace(
            n_components=3, cumulative_explained_variance=0.99))
    monkeypatch.setattr(script, "rollout_split_factory", lambda *args: (lambda split, cache: None))
    calls = []
    monkeypatch.setattr(script, "run_operator", lambda _args, _problem, experiment: calls.append(experiment))
    script.main()
    assert [experiment.model_id for experiment in calls] == [script.MODEL_IDS["data"], script.MODEL_IDS["physics"]]
    assert {experiment.protocol for experiment in calls} == {"rollout-one-step-v1"}
    assert calls[0].search_space["physics_weight"] == 0.0
    assert calls[1].search_space["physics_weight"] != 0.0
