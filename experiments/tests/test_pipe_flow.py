"""Tests for the analytical circular-pipe dataset generator."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from experiments.pipe_flow.dataset_generator import (
    HagenPoiseuille,
    HagenPoiseuillePipeFlowSim,
    hagen_poiseuille_velocity,
)
from physicsnemo.sym.eq.phy_informer import PhysicsInformer

from chem_operator.datasets import ChemOperatorDataset, SimulationDatasetGenerator
from chem_operator.sampling import Constant


def _params(**overrides: float | int) -> dict[str, float | int]:
    params: dict[str, float | int] = {
        "radius": 1.0e-3,
        "length": 1.0,
        "dynamic_viscosity": 1.0e-3,
        "density": 1000.0,
        "pressure_drop": 80.0,
        "n_radial_points": 128,
    }
    params.update(overrides)
    return params


def test_analytical_profile_and_flow_rate() -> None:
    """The exact profile satisfies its boundary and integral properties."""
    params = _params(n_radial_points=10_001)
    radius = float(params["radius"])
    length = float(params["length"])
    viscosity = float(params["dynamic_viscosity"])
    pressure_drop = float(params["pressure_drop"])
    pressure_gradient = -pressure_drop / length

    radial_coordinate = torch.linspace(
        0.0, radius, int(params["n_radial_points"]), dtype=torch.float64
    )
    velocity = hagen_poiseuille_velocity(
        radial_coordinate,
        radius=radius,
        dynamic_viscosity=viscosity,
        pressure_gradient=pressure_gradient,
    )

    expected_max_velocity = pressure_drop * radius**2 / (4.0 * viscosity * length)
    expected_flow_rate = (
        np.pi * radius**4 * pressure_drop / (8.0 * viscosity * length)
    )
    numerical_flow_rate = torch.trapezoid(
        2.0 * torch.pi * radial_coordinate * velocity,
        radial_coordinate,
    )

    assert velocity[0].item() == pytest.approx(expected_max_velocity)
    assert velocity[-1].item() == pytest.approx(0.0, abs=1.0e-15)
    assert torch.all(torch.diff(velocity) <= 0.0)
    assert numerical_flow_rate.item() == pytest.approx(
        expected_flow_rate, rel=1.0e-7
    )


def test_simulator_record_and_laminar_validation() -> None:
    """The simulator emits the schema and rejects non-laminar cases."""
    simulator = HagenPoiseuillePipeFlowSim()
    case = simulator.make_case(_params())
    record = simulator.run_case(case)

    assert record.coordinates["r"].shape == (128,)
    assert record.fields["velocity"].shape == (128,)
    assert record.coordinates["r"][0] == pytest.approx(0.0)
    assert record.coordinates["r"][-1] == pytest.approx(1.0e-3)
    assert record.constants["pressure_gradient"] == pytest.approx(-80.0)
    assert record.metadata["reynolds_number"] < 2300.0
    assert record.metadata["units"]["velocity"] == "m/s"

    turbulent_case = simulator.make_case(
        _params(radius=1.0e-2, length=0.1, pressure_drop=1000.0)
    )
    with pytest.raises(ValueError, match="must remain laminar"):
        simulator.run_case(turbulent_case)


def test_hdf5_round_trip(tmp_path) -> None:
    """Generated records remain usable through ChemOperator's HDF5 reader."""
    values = _params(n_radial_points=16)
    simulator = HagenPoiseuillePipeFlowSim(
        parameter_space={name: Constant(value) for name, value in values.items()}
    )
    generator = SimulationDatasetGenerator(simulator, tmp_path, seed=7)
    splits = generator.generate_splits(n_cases=3)
    generator.save_splits(splits)

    dataset = ChemOperatorDataset(
        tmp_path / "pipe_flow_train.h5",
        task="field_map",
        coordinate_name="r",
        input_fields=("velocity",),
        output_fields=("velocity",),
        constant_inputs=(
            "radius",
            "length",
            "dynamic_viscosity",
            "density",
            "pressure_drop",
            "pressure_gradient",
        ),
        dtype=torch.float64,
    )
    try:
        sample = dataset[0]
        assert sample["input_fields"]["velocity"].shape == (1,)
        assert sample["output_fields"]["velocity"].shape == (15,)
        assert sample["output_coordinates"]["r"].shape == (15,)
        assert sample["constant_inputs"]["radius"].ndim == 0
        assert sample["metadata"]["equation"] == "Hagen-Poiseuille"
    finally:
        dataset.close()


def test_physics_informer_residual_for_exact_profile() -> None:
    """PhysicsInformer evaluates the exact cylindrical residual as zero."""
    radius = 1.0e-3
    dynamic_viscosity_value = 1.0e-3
    pressure_gradient_value = -80.0

    radial_coordinate = torch.linspace(
        0.0, radius, 64, dtype=torch.float64
    ).reshape(-1, 1)
    radial_coordinate.requires_grad_(True)
    velocity = hagen_poiseuille_velocity(
        radial_coordinate,
        radius=radius,
        dynamic_viscosity=dynamic_viscosity_value,
        pressure_gradient=pressure_gradient_value,
    )
    dynamic_viscosity = torch.full_like(
        radial_coordinate, dynamic_viscosity_value
    )
    pressure_gradient = torch.full_like(
        radial_coordinate, pressure_gradient_value
    )

    physics = PhysicsInformer(
        required_outputs=["momentum"],
        equations=HagenPoiseuille(),
        grad_method="autodiff",
        device="cpu",
    )
    residual = physics.forward(
        {
            "coordinates": radial_coordinate,
            "x": radial_coordinate,
            "velocity": velocity,
            "dynamic_viscosity": dynamic_viscosity,
            "pressure_gradient": pressure_gradient,
        }
    )["momentum"]

    torch.testing.assert_close(
        residual,
        torch.zeros_like(residual),
        rtol=0.0,
        atol=1.0e-12,
    )


def test_physics_deeponet_canonical_run(tmp_path):
    """Autodiff residuals work in shared training, validation, and saved plots."""
    from argparse import Namespace

    from experiments.pipe_flow import physics_deeponet as model_script
    from experiments.pipe_flow.common import PROBLEM
    from experiments.pipe_flow.physics_data import (
        PhysicsPipeDataset,
        fit_physics_normalization,
        load_physics_split,
    )

    from chem_operator.experiments import (
        ExperimentRunner,
        RunContext,
        load_run,
        operator_spec,
    )
    from chem_operator.plotting import plot_operator_runs
    generator = SimulationDatasetGenerator(HagenPoiseuillePipeFlowSim(), tmp_path / "data")
    records = [generator.simulator.run_case(generator.simulator.make_case(_params(pressure_drop=p,n_radial_points=8)))
               for p in (40.,60.,80.)]
    for split in ("train","valid","test"):
        generator.save_split(split,records)
    statistics = fit_physics_normalization(load_physics_split(tmp_path / "data","train",None))
    data = PhysicsPipeDataset(load_physics_split(tmp_path / "data","train",None), statistics)
    config = dict(width=4,depth=1,latent_width=4,activation="tanh",learning_rate=1e-3,
                  weight_decay=0.,batch_size=2,epochs=1,pde_weight=1e-4)
    context = RunContext.create(tmp_path / "runs",problem="pipe_flow",model="physics_deeponet_physics",run_id="smoke",seed=42)
    args = Namespace(data_dir=tmp_path / "data",samples=1,tune_epochs=1,plot_cases=2,max_cases=None)
    trainer = model_script.make_trainer(config,context,statistics)
    result = ExperimentRunner(context,operator_spec(args,PROBLEM,"physics_deeponet_physics")).run(
        trainer,data,data,data,config=config,evaluator=lambda t,d,c: model_script.evaluate_run(t,d,c,statistics,cases=2))
    assert result.evaluation.metrics["pde_loss"] >= 0
    # Selection and the reported headline are the same per-case normalized quantity.
    assert trainer.checkpoint_metric == "normalized_relative_l2"
    assert result.evaluation.metrics["normalized_relative_l2"] == pytest.approx(
        result.training.metrics["validation_normalized_relative_l2"], rel=1e-5)
    assert result.training.metadata["checkpoint_reload_verified"]
    assert load_run(context.paths.run_dir).manifest["status"] == "completed"
    assert all(path.is_file() for path in plot_operator_runs([context.paths.run_dir],tmp_path / "plots"))


def _profile_split(tmp_path):
    """Write a tiny steady-pipe split and return its training rows and normalization."""
    from experiments.pipe_flow.physics_data import (
        fit_physics_normalization,
        load_physics_split,
    )

    generator = SimulationDatasetGenerator(HagenPoiseuillePipeFlowSim(), tmp_path / "data")
    records = [generator.simulator.run_case(generator.simulator.make_case(_params(pressure_drop=p, n_radial_points=8)))
               for p in (40., 60., 80.)]
    for split in ("train", "valid", "test"):
        generator.save_split(split, records)
    training = load_physics_split(tmp_path / "data", "train", None)
    return training, fit_physics_normalization(training)


def _run_profile_model(tmp_path, model_script, variant, config, make_trainer, statistics, data):
    """Train and evaluate a profile model through the runner; return the result and its context."""
    from argparse import Namespace

    from experiments.pipe_flow.common import PROBLEM
    from experiments.pipe_flow.physics_data import evaluate_profiles

    from chem_operator.experiments import (
        ExperimentRunner,
        RunContext,
        load_run,
        operator_spec,
    )

    space = model_script.search_space(variant)
    # Fixed weights come from the search space; a tuned weight gets a small value.
    weights = {name: space[name] if isinstance(space[name], float) else 1e-4
               for name in ("pde_weight", "boundary_weight")}
    config = {**config, **weights, "learning_rate": 1e-3, "weight_decay": 0., "batch_size": 2, "epochs": 1}
    model_id = model_script.MODEL_IDS[variant]
    context = RunContext.create(tmp_path / "runs", problem="pipe_flow", model=model_id, run_id="profile", seed=42)
    args = Namespace(data_dir=tmp_path / "data", samples=1, tune_epochs=1, plot_cases=2, max_cases=None)
    result = ExperimentRunner(context, operator_spec(args, PROBLEM, model_id)).run(
        make_trainer(config, context), data, data, data, config=config,
        evaluator=lambda t, d, c: evaluate_profiles(t, d, c, statistics, cases=2))
    assert {"pde_loss", "boundary_loss", "shared_pde_residual_mse"} <= set(result.evaluation.metrics)
    assert load_run(context.paths.run_dir).manifest["status"] == "completed"
    return result, context


@pytest.mark.parametrize("variant", ["data", "physics"])
def test_physics_pod_deeponet_canonical_run(tmp_path, variant):
    """The POD-DeepONet saves its basis and reports test residuals in both variants."""
    from experiments.pipe_flow import physics_pod_deeponet as model_script
    from experiments.pipe_flow.physics_data import PipeProfileDataset

    from chem_operator.models import PODTransform

    training, statistics = _profile_split(tmp_path)
    pod = model_script.fit_profile_pod(training, statistics)
    _, context = _run_profile_model(
        tmp_path, model_script, variant, {"width": 4, "depth": 1, "activation": "tanh"},
        lambda config, context: model_script.make_trainer(config, context, statistics, pod),
        statistics, PipeProfileDataset(training, statistics),
    )
    checkpoint = torch.load(context.paths.checkpoint(), map_location="cpu", weights_only=True)
    restored = PODTransform.from_state_dict(checkpoint["metadata"]["pod"])
    assert restored.n_components == pod.n_components


@pytest.mark.parametrize("variant", ["data", "physics"])
def test_physics_fno_canonical_run(tmp_path, variant):
    """The PhysicsNeMo FNO trains through the shared trainer and reports test residuals in both variants."""
    from experiments.pipe_flow import physics_fno as model_script
    from experiments.pipe_flow.physics_data import PipeProfileDataset

    training, statistics = _profile_split(tmp_path)
    config = {"modes": 2, "latent_channels": 4, "n_layers": 1, "padding": 2,
              "decoder_layers": 1, "decoder_layer_size": 4}
    _run_profile_model(
        tmp_path, model_script, variant, config,
        lambda config, context: model_script.make_trainer(config, context, statistics),
        statistics, PipeProfileDataset(training, statistics),
    )
