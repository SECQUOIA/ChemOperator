"""PhysicsNeMo checks for the coupled PFR/cylindrical-wall simulator."""

# PhysicsNeMo must see the Warp cache setting before it is imported.
# pylint: disable=wrong-import-position,too-many-locals

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("WARP_CACHE_PATH", "/tmp/warp")

import pytest
import torch
from experiments.pfr_heat import deeponet_fno as HYBRID_SCRIPT
from experiments.pfr_heat import fno as FNO_SCRIPT
from experiments.pfr_heat import pod_deeponet_fno as POD_SCRIPT
from experiments.pfr_heat.common import (
    CoupledPFRHeatDataset,
    fit_normalizers,
    raw_dataset,
)
from experiments.pfr_heat.dataset_generator import PFRHeatSim, PlugFlowReactor
from physicsnemo.sym.eq.phy_informer import PhysicsInformer

from chem_operator.datasets import SimulationDatasetGenerator

InformerCache = FNO_SCRIPT.InformerCache
PFR_OUTPUTS = FNO_SCRIPT.PFR_OUTPUTS
model_from_config = FNO_SCRIPT.model_from_config
physics_losses = FNO_SCRIPT.physics_losses


def _small_case(simulator: PFRHeatSim, **overrides):
    """Return a cheap coupled solution suitable for FNO adapter tests."""
    params = {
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
    params.update(overrides)
    record = simulator.run_case(simulator.make_case(params))
    record.metadata["params"] = params
    return record


def _small_config() -> dict[str, float | int]:
    return {
        "pfr_modes": 3,
        "wall_modes_z": 3,
        "wall_modes_r": 2,
        "latent_channels": 4,
        "n_layers": 2,
        "padding": 0,
        "decoder_layers": 1,
        "decoder_layer_size": 8,
        "learning_rate": 1.0e-3,
        "weight_decay": 0.0,
        "batch_size": 1,
        "species_pde_weight": 0.0,
        "gas_energy_pde_weight": 0.0,
        "wall_energy_pde_weight": 0.0,
        "boundary_weight": 0.0,
    }


def _small_hybrid_config() -> dict[str, float | int | str]:
    return {
        "branch_width": 8,
        "trunk_width": 8,
        "depth": 2,
        "latent_width": 4,
        "activation": "gelu",
        "wall_modes_z": 3,
        "wall_modes_r": 2,
        "wall_latent_channels": 4,
        "wall_n_layers": 2,
        "wall_padding": 0,
        "wall_decoder_layers": 1,
        "wall_decoder_layer_size": 8,
        "learning_rate": 1.0e-3,
        "weight_decay": 0.0,
        "batch_size": 1,
        "species_pde_weight": 0.0,
        "gas_energy_pde_weight": 0.0,
        "wall_energy_pde_weight": 0.0,
        "boundary_weight": 0.0,
    }


def _small_pod_hybrid_config() -> dict[str, float | int | str]:
    config = _small_hybrid_config()
    del config["trunk_width"], config["latent_width"]
    return config


def _pod_cases(simulator: PFRHeatSim):
    """Return several distinct cheap cases so POD has a nontrivial basis."""
    return [
        _small_case(simulator),
        _small_case(simulator, inlet_temperature=370.0, outer_temperature=330.0),
        _small_case(simulator, inlet_flow_a=60.0, interface_biot=2.5),
    ]


def test_variant_search_spaces_zero_all_data_weights() -> None:
    """All PFR-heat architectures expose fixed-zero data-only spaces."""
    for module in (FNO_SCRIPT, HYBRID_SCRIPT, POD_SCRIPT):
        data_space = module.search_space("data")
        assert all(
            data_space[key] == 0.0 for key in FNO_SCRIPT.PHYSICS_WEIGHT_KEYS
        )
        physics_space = module.search_space("physics")
        assert all(
            physics_space[key] != 0.0 for key in FNO_SCRIPT.PHYSICS_WEIGHT_KEYS
        )


def test_data_trainers_force_zero_weights_and_skip_residuals(monkeypatch) -> None:
    """Explicit configs cannot enable residual work in data-only training."""

    class Normalizer:
        def state_dict(self):
            return {}

    class TrainingModel:
        training = True

        def __call__(self, *inputs):
            del inputs
            return {"pfr": torch.ones(1), "wall": torch.ones(1)}

    context = SimpleNamespace(device=torch.device("cpu"))
    normalizer = Normalizer()
    for module, config in (
        (FNO_SCRIPT, _small_config()),
        (HYBRID_SCRIPT, _small_hybrid_config()),
    ):
        config.update({key: 0.1 for key in FNO_SCRIPT.PHYSICS_WEIGHT_KEYS})
        monkeypatch.setattr(
            module,
            "physics_losses",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("data training computed physics losses")
            ),
        )
        trainer = module.make_trainer(
            config,
            context,
            normalizer,
            normalizer,
            (9, 7),
            variant="data",
        )
        assert all(
            trainer.config[key] == 0.0 for key in FNO_SCRIPT.PHYSICS_WEIGHT_KEYS
        )
        batch = {}
        trainer.forward_adapter(TrainingModel(), (), batch)
        assert all(value == 0.0 for value in batch["physics_losses"].values())


@pytest.mark.parametrize("variant", ["data", "physics"])
def test_trainers_skip_validation_residuals_when_told(monkeypatch, variant) -> None:
    """Tuning-trial validation (compute_physics=False) builds no residuals."""

    class Normalizer:
        def state_dict(self):
            return {}

    class EvalModel:
        training = False

        def __call__(self, *inputs):
            del inputs
            return {"pfr": torch.ones(1), "wall": torch.ones(1)}

    context = SimpleNamespace(device=torch.device("cpu"))
    for module, config in (
        (FNO_SCRIPT, _small_config()),
        (HYBRID_SCRIPT, _small_hybrid_config()),
    ):
        config.update({key: 0.1 for key in FNO_SCRIPT.PHYSICS_WEIGHT_KEYS})
        monkeypatch.setattr(
            module,
            "physics_losses",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("validation computed physics losses")
            ),
        )
        trainer = module.make_trainer(
            config, context, Normalizer(), Normalizer(), (9, 7), variant=variant
        )
        assert [term.name for term in trainer.loss_terms if term.physics] == [
            "species_pde_loss", "gas_energy_pde_loss", "wall_energy_pde_loss", "boundary_loss",
        ]
        batch = {}
        trainer.forward_adapter(EvalModel(), (), batch, compute_physics=False)
        assert all(value == 0.0 for value in batch["physics_losses"].values())


def test_simulated_solution_has_near_zero_physics_loss() -> None:
    """The BVP solution satisfies both PhysicsNeMo PDEs and their BCs."""
    params = {
        "inlet_flow_a": 100.0,
        "inlet_concentration_a": 0.1,
        "inlet_temperature": 393.15,
        "outer_temperature": 323.15,
        "volumetric_heat_transfer": 4000.0,
        "wall_aspect_ratio_sq": 0.2,
        "interface_biot": 1.5,
        "inner_radius": 1.0,
        "outer_radius": 2.0,
        "n_axial_points": 401,
        "n_radial_points": 21,
        "tolerance": 1.0e-6,
        "max_nodes": 10_000,
    }
    simulator = PFRHeatSim()
    record = simulator.run_case(simulator.make_case(params))
    constants = simulator.constants
    z, r = record.coordinates["z"], record.coordinates["r"]
    dz, dr = float(z[1] - z[0]), float(r[1] - r[0])

    def field(values) -> torch.Tensor:
        return torch.as_tensor(values, dtype=torch.float64)[None]

    def case(name) -> torch.Tensor:
        return torch.tensor([[params[name]]], dtype=torch.float64)

    flows = record.fields["F"] / constants.flow_scale
    gas_temperature = field(
        record.fields["T_gas"] / constants.temperature_scale
    )
    solid_temperature = field(
        record.fields["T_solid"] / constants.temperature_scale
    )
    cache = InformerCache(torch.device("cpu"))
    reactor_inputs = {"t_wall": solid_temperature[:, 1:-1, 0]}
    for name, values in (
        ("f_a", field(flows[:, 0])),
        ("f_b", field(flows[:, 1])),
        ("f_c", field(flows[:, 2])),
        ("t_gas", gas_temperature),
    ):
        reactor_inputs.update(FNO_SCRIPT.stencil(name, values, {"x": 1}))
    for name in (
        "inlet_concentration_a", "inlet_temperature", "volumetric_heat_transfer",
    ):
        reactor_inputs[name] = case(name)
    gas_residuals = cache.reactor(dz).forward(reactor_inputs)
    wall_inputs = FNO_SCRIPT.stencil(
        "t_solid", solid_temperature, {"x": 1, "y": 2}
    )
    wall_inputs["y"] = field(r[1:-1]).expand_as(wall_inputs["t_solid"])
    wall_inputs["wall_aspect_ratio_sq"] = case("wall_aspect_ratio_sq")[..., None]
    solid_residual = cache.wall(dz, dr).forward(wall_inputs)["solid_heat"]

    interior_loss = sum(
        residual.square().mean() for residual in gas_residuals.values()
    ) + solid_residual.square().mean()
    interface_gradient = (
        -3.0 * solid_temperature[..., 0]
        + 4.0 * solid_temperature[..., 1]
        - solid_temperature[..., 2]
    ) / (2.0 * dr)
    axial_gradient = torch.gradient(
        solid_temperature[0], spacing=(dz, dr), edge_order=2
    )[0]
    boundary_loss = (
        (
            field(flows[0])
            - field(
                [params["inlet_flow_a"] / constants.flow_scale, 0.0, 0.0]
            )
        )
        .square()
        .mean()
        + (
            gas_temperature[..., 0]
            - params["inlet_temperature"] / constants.temperature_scale
        ).square().mean()
        + (
            solid_temperature[..., -1]
            - params["outer_temperature"] / constants.temperature_scale
        ).square().mean()
        + axial_gradient[[0, -1]].square().mean()
        + (
            interface_gradient
            - params["interface_biot"]
            * (solid_temperature[..., 0] - gas_temperature)
        ).square().mean()
    )
    physics_loss = interior_loss + boundary_loss

    assert record.metadata["physicsnemo_pdes"] == {
        "reactor": "PlugFlowReactor",
        "solid": "CylindricalWall",
    }
    assert physics_loss.item() < 1.0e-3


def test_coupled_fno_adapter_shapes_and_wall_gradient(tmp_path) -> None:
    """The wall consumes predicted gas temperature without target leakage."""
    simulator = PFRHeatSim()
    generator = SimulationDatasetGenerator(simulator, tmp_path)
    generator.save_split("train", [_small_case(simulator)])
    raw = raw_dataset(tmp_path, "train")
    try:
        pfr_normalizer, wall_normalizer, shape = fit_normalizers(raw)
        dataset = CoupledPFRHeatDataset(
            raw, pfr_normalizer, wall_normalizer, shape
        )
        sample = dataset[0]
        assert sample["pfr_x"].shape == (4, 9)
        assert sample["pfr_branch"].shape == (4,)
        assert sample["pfr_y"].shape == (4, 9)
        assert sample["wall_conditions"].shape == (1, 9, 7)
        assert sample["wall_y"].shape == (1, 9, 7)
        assert PFR_OUTPUTS == ("F_A", "F_B", "F_C", "T_gas")
        batch = {
            name: value.unsqueeze(0) for name, value in sample.items()
        }
        exact_losses = physics_losses(
            {"pfr": batch["pfr_y"], "wall": batch["wall_y"]},
            batch,
            pfr_normalizer,
            wall_normalizer,
            InformerCache(torch.device("cpu")),
        )
        # The deliberately coarse 9x7 smoke grid has appreciable wall-FD error.
        assert max(float(value) for value in exact_losses.values()) < 1.0e-1

        model = model_from_config(
            _small_config(), pfr_normalizer, wall_normalizer, torch.device("cpu")
        )
        prediction = model(
            sample["pfr_x"].unsqueeze(0),
            sample["wall_conditions"].unsqueeze(0),
        )
        assert prediction["pfr"].shape == (1, 4, 9)
        assert prediction["wall"].shape == (1, 1, 9, 7)
        prediction["wall"].square().mean().backward()
        gradient = sum(
            float(parameter.grad.abs().sum())
            for parameter in model.pfr.parameters()
            if parameter.grad is not None
        )
        assert gradient > 0.0
    finally:
        raw.close()


def test_physics_losses_use_every_case_in_a_batch(tmp_path) -> None:
    """A batch's losses are the mean of its cases' losses, from one informer pair."""
    simulator = PFRHeatSim()
    generator = SimulationDatasetGenerator(simulator, tmp_path)
    generator.save_split("train", _pod_cases(simulator))
    raw = raw_dataset(tmp_path, "train")
    try:
        pfr_normalizer, wall_normalizer, shape = fit_normalizers(raw)
        dataset = CoupledPFRHeatDataset(
            raw, pfr_normalizer, wall_normalizer, shape
        )
        samples = [dataset[index] for index in range(len(dataset))]
        torch.manual_seed(0)
        predictions = [
            {"pfr": torch.randn_like(sample["pfr_y"]),
             "wall": torch.randn_like(sample["wall_y"])}
            for sample in samples
        ]
        cache = InformerCache(torch.device("cpu"))
        single = [
            physics_losses(
                {name: value[None] for name, value in prediction.items()},
                {name: value[None] for name, value in sample.items()},
                pfr_normalizer, wall_normalizer, cache,
            )
            for prediction, sample in zip(predictions, samples)
        ]
        batched = physics_losses(
            {name: torch.stack([p[name] for p in predictions]) for name in ("pfr", "wall")},
            {name: torch.stack([s[name] for s in samples]) for name in samples[0]},
            pfr_normalizer, wall_normalizer, cache,
        )
        for name, value in batched.items():
            expected = torch.stack([losses[name] for losses in single]).mean()
            assert torch.allclose(value, expected, rtol=1.0e-5), name
        assert len(cache.reactors) == len(cache.walls) == 1
    finally:
        raw.close()


def test_reactor_flow_floors_only_bound_vanishing_flow_sums() -> None:
    """Physical flows give the plain residuals; zero flows give finite ones."""
    reactor_outputs = ["flow_a", "flow_b", "flow_c", "gas_energy"]
    plain = PhysicsInformer(
        reactor_outputs, PlugFlowReactor(), "meshless_finite_difference",
        fd_dx=0.1, device="cpu",
    )
    floored = InformerCache(torch.device("cpu")).reactor(0.1)

    def inputs(f_a, f_b, f_c):
        shape = (2, 5)
        values = {"f_a": f_a, "f_b": f_b, "f_c": f_c, "t_gas": 0.6}
        reactor_inputs = {"t_wall": torch.full(shape, 0.55)}
        for name, value in values.items():
            for key in (name, f"{name}>>x::1", f"{name}>>x::-1"):
                reactor_inputs[key] = torch.full(shape, value)
        for name, value in (
            ("inlet_concentration_a", 0.075), ("inlet_temperature", 390.0),
            ("volumetric_heat_transfer", 4000.0),
        ):
            reactor_inputs[name] = torch.full((2, 1), value)
        return reactor_inputs

    physical = inputs(0.3, 0.05, 0.05)
    expected = plain.forward(physical)
    for name, residual in floored.forward(physical).items():
        assert torch.equal(residual, expected[name]), name

    no_flow = inputs(0.0, 0.0, 0.0)
    assert not torch.isfinite(plain.forward(no_flow)["gas_energy"]).all()
    for name, residual in floored.forward(no_flow).items():
        assert torch.isfinite(residual).all(), name


def test_physics_losses_stay_finite_for_gas_below_zero_kelvin(tmp_path) -> None:
    """A predicted gas temperature below 0 K can't overflow the reaction rates."""
    simulator = PFRHeatSim()
    generator = SimulationDatasetGenerator(simulator, tmp_path)
    generator.save_split("train", [_small_case(simulator)])
    raw = raw_dataset(tmp_path, "train")
    try:
        pfr_normalizer, wall_normalizer, shape = fit_normalizers(raw)
        sample = CoupledPFRHeatDataset(
            raw, pfr_normalizer, wall_normalizer, shape
        )[0]
        batch = {name: value[None] for name, value in sample.items()}
        pfr = batch["pfr_y"].clone()
        pfr[:, 3] = pfr_normalizer.normalize(
            torch.full_like(pfr[:, 3], -50.0), "T_gas"
        )
        pfr.requires_grad_(True)
        losses = physics_losses(
            {"pfr": pfr, "wall": batch["wall_y"]},
            batch,
            pfr_normalizer,
            wall_normalizer,
            InformerCache(torch.device("cpu")),
        )
        torch.stack(list(losses.values())).sum().backward()
        assert all(torch.isfinite(value) for value in losses.values()), losses
        assert torch.isfinite(pfr.grad).all()
    finally:
        raw.close()


def test_coupled_deeponet_fno_shapes_physics_and_wall_gradient(tmp_path) -> None:
    """The wall FNO consumes reactor DeepONet predictions end to end."""
    simulator = PFRHeatSim()
    generator = SimulationDatasetGenerator(simulator, tmp_path)
    generator.save_split("train", [_small_case(simulator)])
    raw = raw_dataset(tmp_path, "train")
    try:
        pfr_normalizer, wall_normalizer, shape = fit_normalizers(raw)
        dataset = CoupledPFRHeatDataset(
            raw, pfr_normalizer, wall_normalizer, shape
        )
        sample = dataset[0]
        model = HYBRID_SCRIPT.model_from_config(
            _small_hybrid_config(),
            pfr_normalizer,
            wall_normalizer,
            torch.device("cpu"),
        )
        prediction = model(
            sample["pfr_branch"].unsqueeze(0),
            sample["z"].unsqueeze(0),
            sample["wall_conditions"].unsqueeze(0),
        )
        assert prediction["pfr"].shape == (1, 4, 9)
        assert prediction["wall"].shape == (1, 1, 9, 7)
        assert model.pfr_bias.shape == (4,)

        batch = {name: value.unsqueeze(0) for name, value in sample.items()}
        losses = physics_losses(
            prediction,
            batch,
            pfr_normalizer,
            wall_normalizer,
            InformerCache(torch.device("cpu")),
        )
        assert set(losses) == {"species_pde", "gas_energy_pde", "wall_energy_pde", "boundary"}
        assert all(torch.isfinite(value) for value in losses.values())

        prediction["wall"].square().mean().backward()
        gradient = sum(
            float(parameter.grad.abs().sum())
            for parameter in model.branch.parameters()
            if parameter.grad is not None
        )
        assert gradient > 0.0
    finally:
        raw.close()


def test_coupled_fno_checkpoint_round_trip(tmp_path) -> None:
    """One checkpoint restores both branches and their normalization state."""
    simulator = PFRHeatSim()
    data_path = tmp_path / "data"
    generator = SimulationDatasetGenerator(simulator, data_path)
    generator.save_split("train", [_small_case(simulator)])
    raw = raw_dataset(data_path, "train")
    try:
        pfr_normalizer, wall_normalizer, shape = fit_normalizers(raw)
        dataset = CoupledPFRHeatDataset(
            raw, pfr_normalizer, wall_normalizer, shape
        )
        sample = dataset[0]
        config = _small_config()
        model = model_from_config(
            config, pfr_normalizer, wall_normalizer, torch.device("cpu")
        ).eval()
        from chem_operator.experiments import RunContext
        context = RunContext.create(tmp_path,problem="pfr_heat",model="fno",run_id="test",seed=42)
        config.update(epochs=1,batch_size=1,learning_rate=1e-3,weight_decay=0,
                      species_pde_weight=1e-4,gas_energy_pde_weight=1e-4,wall_energy_pde_weight=1e-4,boundary_weight=1e-4)
        trainer = FNO_SCRIPT.make_trainer(config,context,pfr_normalizer,wall_normalizer,shape)
        training = trainer.fit(dataset,dataset,context)
        model = trainer.model
        restored_trainer = FNO_SCRIPT.make_trainer(config,context,pfr_normalizer,wall_normalizer,shape)
        restored_trainer.load_checkpoint(training.checkpoint,context)
        restored = restored_trainer.model
        restored_shape = tuple(restored_trainer.checkpoint_metadata["shape"])
        outcome = FNO_SCRIPT.evaluate_run(trainer,dataset,context,pfr_normalizer,wall_normalizer,cases=1)
        assert outcome.reconstructions["wall_prediction"].shape == (1,1,9,7)
        assert "wall_energy_pde_loss" in outcome.metrics
        with torch.no_grad():
            expected = model(
                sample["pfr_x"].unsqueeze(0),
                sample["wall_conditions"].unsqueeze(0),
            )
            actual = restored(
                sample["pfr_x"].unsqueeze(0),
                sample["wall_conditions"].unsqueeze(0),
            )
        assert restored_shape == shape
        assert torch.equal(actual["pfr"], expected["pfr"])
        assert torch.equal(actual["wall"], expected["wall"])
    finally:
        raw.close()


def test_coupled_deeponet_fno_checkpoint_round_trip(tmp_path) -> None:
    """The hybrid checkpoint restores both components and evaluation metadata."""
    simulator = PFRHeatSim()
    data_path = tmp_path / "data"
    generator = SimulationDatasetGenerator(simulator, data_path)
    generator.save_split("train", [_small_case(simulator)])
    raw = raw_dataset(data_path, "train")
    try:
        pfr_normalizer, wall_normalizer, shape = fit_normalizers(raw)
        dataset = CoupledPFRHeatDataset(
            raw, pfr_normalizer, wall_normalizer, shape
        )
        sample = dataset[0]
        config = _small_hybrid_config()
        config["epochs"] = 1
        from chem_operator.experiments import RunContext

        context = RunContext.create(
            tmp_path,
            problem="pfr_heat",
            model="deeponet_fno",
            run_id="test",
            seed=42,
        )
        trainer = HYBRID_SCRIPT.make_trainer(
            config, context, pfr_normalizer, wall_normalizer, shape
        )
        training = trainer.fit(dataset, dataset, context)
        restored_trainer = HYBRID_SCRIPT.make_trainer(
            config, context, pfr_normalizer, wall_normalizer, shape
        )
        restored_trainer.load_checkpoint(training.checkpoint, context)
        assert restored_trainer.checkpoint_metadata["components"] == {
            "reactor": "PhysicsNeMo FullyConnected DeepONet",
            "wall": "PhysicsNeMo FNO",
        }
        outcome = HYBRID_SCRIPT.evaluate_run(
            trainer,
            dataset,
            context,
            pfr_normalizer,
            wall_normalizer,
            cases=1,
        )
        assert outcome.reconstructions["pfr_prediction"].shape == (1, 4, 9)
        assert outcome.reconstructions["wall_prediction"].shape == (1, 1, 9, 7)
        assert {
            "normalized_relative_l2_loss",
            "species_pde_loss",
            "gas_energy_pde_loss",
            "wall_energy_pde_loss",
            "boundary_loss",
        }.issubset(outcome.metrics)
        with torch.no_grad():
            inputs = (
                sample["pfr_branch"].unsqueeze(0),
                sample["z"].unsqueeze(0),
                sample["wall_conditions"].unsqueeze(0),
            )
            expected = trainer.model(*inputs)
            actual = restored_trainer.model(*inputs)
        assert torch.equal(actual["pfr"], expected["pfr"])
        assert torch.equal(actual["wall"], expected["wall"])
    finally:
        raw.close()


def test_pod_search_space_fixes_latent_width_to_pod_rank() -> None:
    """The POD hybrid has no trunk and records the fitted POD rank."""
    space = POD_SCRIPT.search_space("physics", SimpleNamespace(n_components=5))
    assert "trunk_width" not in space
    assert space["latent_width"] == 5


def test_coupled_pod_deeponet_fno_shapes_physics_and_wall_gradient(tmp_path) -> None:
    """The wall FNO consumes POD-decoded reactor predictions end to end."""
    simulator = PFRHeatSim()
    generator = SimulationDatasetGenerator(simulator, tmp_path)
    generator.save_split("train", _pod_cases(simulator))
    raw = raw_dataset(tmp_path, "train")
    try:
        pfr_normalizer, wall_normalizer, shape = fit_normalizers(raw)
    finally:
        raw.close()
    pod = POD_SCRIPT.fit_reactor_pod(
        tmp_path, pfr_normalizer, wall_normalizer, shape
    )
    assert pod.output_shape == (4, 9)
    assert 1 <= pod.n_components <= 3
    raw = raw_dataset(tmp_path, "train")
    try:
        dataset = CoupledPFRHeatDataset(
            raw, pfr_normalizer, wall_normalizer, shape
        )
        batch = {
            name: torch.stack([dataset[i][name] for i in range(2)])
            for name in dataset[0]
        }
        model = POD_SCRIPT.model_from_config(
            _small_pod_hybrid_config(),
            pod,
            pfr_normalizer,
            wall_normalizer,
            torch.device("cpu"),
        )
        prediction = model(
            batch["pfr_branch"], batch["z"], batch["wall_conditions"]
        )
        assert prediction["pfr"].shape == (2, 4, 9)
        assert prediction["wall"].shape == (2, 1, 9, 7)
        assert {"pod_mean", "pod_basis"}.issubset(model.state_dict())

        losses = physics_losses(
            prediction,
            batch,
            pfr_normalizer,
            wall_normalizer,
            InformerCache(torch.device("cpu")),
        )
        assert set(losses) == {"species_pde", "gas_energy_pde", "wall_energy_pde", "boundary"}
        assert all(torch.isfinite(value) for value in losses.values())

        prediction["wall"].square().mean().backward()
        gradient = sum(
            float(parameter.grad.abs().sum())
            for parameter in model.branch.parameters()
            if parameter.grad is not None
        )
        assert gradient > 0.0
        with pytest.raises(ValueError, match="axial points"):
            model(
                batch["pfr_branch"],
                batch["z"][:, :-1],
                batch["wall_conditions"][:, :, :-1],
            )
    finally:
        raw.close()


def test_coupled_pod_deeponet_fno_checkpoint_round_trip(tmp_path) -> None:
    """The POD hybrid checkpoint restores the basis and both components."""
    simulator = PFRHeatSim()
    data_path = tmp_path / "data"
    generator = SimulationDatasetGenerator(simulator, data_path)
    generator.save_split("train", _pod_cases(simulator))
    raw = raw_dataset(data_path, "train")
    try:
        pfr_normalizer, wall_normalizer, shape = fit_normalizers(raw)
    finally:
        raw.close()
    pod = POD_SCRIPT.fit_reactor_pod(
        data_path, pfr_normalizer, wall_normalizer, shape
    )
    raw = raw_dataset(data_path, "train")
    try:
        dataset = CoupledPFRHeatDataset(
            raw, pfr_normalizer, wall_normalizer, shape
        )
        sample = dataset[0]
        config = _small_pod_hybrid_config()
        config.update(epochs=1, species_pde_weight=1e-4, gas_energy_pde_weight=1e-4,
                      wall_energy_pde_weight=1e-4, boundary_weight=1e-4)
        from chem_operator.experiments import RunContext

        context = RunContext.create(
            tmp_path,
            problem="pfr_heat",
            model="pod_deeponet_fno",
            run_id="test",
            seed=42,
        )
        trainer = POD_SCRIPT.make_trainer(
            config, context, pod, pfr_normalizer, wall_normalizer, shape
        )
        training = trainer.fit(dataset, dataset, context)
        restored_trainer = POD_SCRIPT.make_trainer(
            config, context, pod, pfr_normalizer, wall_normalizer, shape
        )
        restored_trainer.load_checkpoint(training.checkpoint, context)
        metadata = restored_trainer.checkpoint_metadata
        assert metadata["components"] == {
            "reactor": "PhysicsNeMo FullyConnected POD-DeepONet",
            "wall": "PhysicsNeMo FNO",
        }
        restored_pod = POD_SCRIPT.PODTransform.from_state_dict(metadata["pod"])
        assert restored_pod.output_shape == pod.output_shape
        assert restored_pod.n_components == pod.n_components
        outcome = POD_SCRIPT.evaluate_run(
            trainer,
            dataset,
            context,
            pfr_normalizer,
            wall_normalizer,
            cases=1,
        )
        assert outcome.reconstructions["pfr_prediction"].shape == (1, 4, 9)
        assert outcome.reconstructions["wall_prediction"].shape == (1, 1, 9, 7)
        assert {
            "normalized_relative_l2_loss", "species_pde_loss", "gas_energy_pde_loss", "wall_energy_pde_loss", "boundary_loss",
        }.issubset(outcome.metrics)
        with torch.no_grad():
            inputs = (
                sample["pfr_branch"].unsqueeze(0),
                sample["z"].unsqueeze(0),
                sample["wall_conditions"].unsqueeze(0),
            )
            expected = trainer.model(*inputs)
            actual = restored_trainer.model(*inputs)
        assert torch.equal(actual["pfr"], expected["pfr"])
        assert torch.equal(actual["wall"], expected["wall"])
    finally:
        raw.close()
