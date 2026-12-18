"""Coupled PhysicsNeMo FNO reactor and FNO wall experiment."""

from __future__ import annotations

import numpy as np
import torch
from physicsnemo.models.fno import FNO
from physicsnemo.sym.eq.phy_informer import PhysicsInformer
from ray import tune
from torch import nn
from torch.utils.data import DataLoader

from chem_operator.experiments import (
    EvaluationOutcome,
    ForwardTimer,
    LossTerm,
    OperatorExperiment,
    OperatorTrainer,
    TimingRecorder,
    parse_operator_args,
    run_operator,
    split_max_cases,
)
from experiments.pfr_heat.common import (
    EVALUATION_BATCH_SIZE,
    EXPECTED_PDES,
    PFR_INPUTS,
    PFR_OUTPUTS,
    PHYSICS_CONSTANTS,
    PROBLEM,
    WALL_CONDITIONS,
    WALL_GAS,
    WALL_OUTPUTS,
    CoupledPFRHeatMetrics,
    coupled_normalized_relative_l2,
    fit_training_normalizers,
    split_factory,
)
from experiments.pfr_heat.dataset_generator import CylindricalWall, PlugFlowReactor

# Floors on what the reactor PDE divides by. Early in training a prediction can
# put the gas temperature below 0 K, where exp(-E/T) overflows, or a flow sum
# at 0; one such batch can make the loss inf, or give a gradient spike that
# ruins training. The training data stay far above all three (T_gas >= 362 K,
# total flow >= 0.15, heat-capacity flow >= 0.068), so their residuals don't
# change. Flows are dimensionless, as in PlugFlowReactor.
MIN_GAS_TEMPERATURE = 100.0  # K
MIN_TOTAL_FLOW = 0.02
MIN_HEAT_CAPACITY_FLOW = 0.01


class CoupledFNO(nn.Module):
    """Acyclic PFR-to-wall pair of PhysicsNeMo FNOs."""

    def __init__(self, config, pfr_normalizer, wall_normalizer):
        super().__init__()
        self.pfr_normalizer = pfr_normalizer
        self.wall_normalizer = wall_normalizer
        common = {
            "latent_channels": int(config["latent_channels"]),
            "num_fno_layers": int(config["n_layers"]),
            "padding": int(config.get("padding", 4)),
            "decoder_layers": int(config.get("decoder_layers", 1)),
            "decoder_layer_size": int(config.get("decoder_layer_size", 32)),
            "coord_features": True,
        }
        self.pfr = FNO(
            in_channels=len(PFR_INPUTS), out_channels=4, dimension=1,
            num_fno_modes=[int(config["pfr_modes"])], **common,
        )
        self.wall = FNO(
            in_channels=1 + len(WALL_CONDITIONS), out_channels=1, dimension=2,
            num_fno_modes=[int(config["wall_modes_z"]), int(config["wall_modes_r"])],
            **common,
        )

    def forward(self, pfr_x, wall_conditions) -> dict[str, torch.Tensor]:
        pfr = self.pfr(pfr_x)
        gas = self.pfr_normalizer.denormalize(pfr[:, 3], "T_gas")
        gas = self.wall_normalizer.normalize(gas, WALL_GAS)
        gas = gas[..., None].expand(-1, -1, wall_conditions.shape[-1])
        wall = self.wall(torch.cat((gas[:, None], wall_conditions), dim=1))
        return {"pfr": pfr, "wall": wall}


def model_from_config(config, pfr_normalizer, wall_normalizer, device):
    return CoupledFNO(config, pfr_normalizer, wall_normalizer).to(device)


class InformerCache:
    """Meshless-finite-difference PhysicsInformers keyed by grid spacing.

    The PDE coefficients are symbols supplied with each batch, so one grid
    needs one reactor and one wall informer.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.reactors = {}
        self.walls = {}

    def reactor(self, dz: float) -> PhysicsInformer:
        if dz not in self.reactors:
            self.reactors[dz] = PhysicsInformer(
                ["flow_a", "flow_b", "flow_c", "gas_energy"],
                PlugFlowReactor(
                    total_flow_floor=MIN_TOTAL_FLOW,
                    heat_capacity_flow_floor=MIN_HEAT_CAPACITY_FLOW,
                ),
                "meshless_finite_difference", fd_dx=dz, device=str(self.device),
            )
        return self.reactors[dz]

    def wall(self, dz: float, dr: float) -> PhysicsInformer:
        key = (dz, dr)
        if key not in self.walls:
            self.walls[key] = PhysicsInformer(
                ["solid_heat"], CylindricalWall(),
                "meshless_finite_difference", fd_dx=[dz, dr],
                device=str(self.device),
            )
        return self.walls[key]


def grid_spacing(coordinate, name):
    """Return the uniform step of ``coordinate`` shared by every case in the batch."""
    steps = coordinate[:, 1:] - coordinate[:, :-1]
    if not torch.allclose(steps, steps[:1, :1].expand_as(steps), rtol=1e-4, atol=1e-7):
        raise ValueError(f"Every case in a batch needs the same uniform {name} spacing.")
    return float(steps[0, 0])


def stencil(name, field, axes):
    """Meshless PhysicsInformer inputs at the interior points 1..n-2.

    ``axes`` maps each PDE coordinate (``"x"``, ``"y"``) to its tensor dim.
    The neighbours are plain slices, so nothing wraps around the ends.
    """
    def interior(axis=None, shift=0):
        out = field
        for name_, dim in axes.items():
            offset = shift if name_ == axis else 0
            out = out.narrow(dim, 1 + offset, field.shape[dim] - 2)
        return out

    inputs = {name: interior()}
    for axis in axes:
        for shift in (1, -1):
            inputs[f"{name}>>{axis}::{shift}"] = interior(axis, shift)
    return inputs


def physical_predictions(prediction, pfr_normalizer, wall_normalizer):
    flows = torch.stack([
        pfr_normalizer.denormalize(prediction["pfr"][:, i], name)
        for i, name in enumerate(PFR_OUTPUTS[:3])
    ], dim=1)
    gas = pfr_normalizer.denormalize(prediction["pfr"][:, 3], "T_gas")
    solid = wall_normalizer.denormalize(prediction["wall"][:, 0], "T_solid")
    return flows, gas, solid


def physics_losses(prediction, batch, pfr_normalizer, wall_normalizer, cache):
    """Return species, gas-energy, wall-conduction, and BC losses.

    The PDE residuals cover the interior points of every case in the batch
    at once; the boundary terms use one-sided differences at the edges. The
    reactor PDE sees the gas temperature floored at ``MIN_GAS_TEMPERATURE``
    and its flow sums floored (see the constants above).
    """
    flows, gas, solid = physical_predictions(
        prediction, pfr_normalizer, wall_normalizer
    )
    constants = batch["physics_constants"].to(flows.device, flows.dtype)
    c = dict(zip(PHYSICS_CONSTANTS, constants.unbind(dim=1), strict=True))
    z, r = batch["z"].to(flows.device), batch["r"].to(flows.device, flows.dtype)
    dz, dr = grid_spacing(z, "z"), grid_spacing(r, "r")
    flows = flows / c["flow_scale"][:, None, None]            # (batch, 3, z)
    gas = gas / c["temperature_scale"][:, None]                # (batch, z)
    solid = solid / c["temperature_scale"][:, None, None]      # (batch, z, r)

    reactor_inputs = {"t_wall": solid[:, 1:-1, 0]}
    for name, field in (
        ("f_a", flows[:, 0]), ("f_b", flows[:, 1]), ("f_c", flows[:, 2]), ("t_gas", gas),
    ):
        reactor_inputs.update(stencil(name, field, {"x": 1}))
    # The point value feeds only the rates (1/T, exp(-E/T)) and the wall heat.
    # dT/dz reads just the neighbours, so it, the inlet BC and the interface
    # term keep the raw prediction.
    reactor_inputs["t_gas"] = torch.maximum(
        reactor_inputs["t_gas"],
        (MIN_GAS_TEMPERATURE / c["temperature_scale"])[:, None],
    )
    for name in ("inlet_concentration_a", "inlet_temperature", "volumetric_heat_transfer"):
        reactor_inputs[name] = c[name][:, None]
    residuals = cache.reactor(dz).forward(reactor_inputs)

    wall_inputs = stencil("t_solid", solid, {"x": 1, "y": 2})
    wall_inputs["y"] = r[:, None, 1:-1].expand_as(wall_inputs["t_solid"])
    wall_inputs["wall_aspect_ratio_sq"] = c["wall_aspect_ratio_sq"][:, None, None]
    wall_residual = cache.wall(dz, dr).forward(wall_inputs)["solid_heat"]

    inlet_flows = torch.stack((
        c["inlet_flow_a"] / c["flow_scale"],
        torch.zeros_like(c["flow_scale"]),
        torch.zeros_like(c["flow_scale"]),
    ), dim=1)
    inlet_flow = (flows[:, :, 0] - inlet_flows).square().mean()
    inlet_gas = (gas[:, 0] - c["inlet_temperature"] / c["temperature_scale"]).square().mean()
    outer = (
        solid[:, :, -1] - (c["outer_temperature"] / c["temperature_scale"])[:, None]
    ).square().mean()
    radial_gradient = (-3 * solid[..., 0] + 4 * solid[..., 1] - solid[..., 2]) / (2 * dr)
    interface = (
        radial_gradient - c["interface_biot"][:, None] * (solid[..., 0] - gas)
    ).square().mean()
    flux_0 = (-3 * solid[:, 0] + 4 * solid[:, 1] - solid[:, 2]) / (2 * dz)
    flux_1 = (3 * solid[:, -1] - 4 * solid[:, -2] + solid[:, -3]) / (2 * dz)
    axial = 0.5 * (flux_0.square().mean() + flux_1.square().mean())
    return {
        "species_pde": torch.stack([
            residuals[name].square().mean()
            for name in ("flow_a", "flow_b", "flow_c")
        ]).mean(),
        "gas_energy_pde": residuals["gas_energy"].square().mean(),
        "wall_energy_pde": wall_residual.square().mean(),
        "boundary": torch.stack((inlet_flow, inlet_gas, outer, interface, axial)).mean(),
    }


# Physics terms are "<stem>_loss", weighted by the tuned "<stem>_weight".
PHYSICS_TERMS = ("species_pde", "gas_energy_pde", "wall_energy_pde", "boundary")
PHYSICS_WEIGHT_KEYS = ("species_pde_weight", "gas_energy_pde_weight", "wall_energy_pde_weight", "boundary_weight")


def search_space(variant="physics"):
    space = {
        "pfr_modes": tune.choice([8, 12, 16]), 
        "wall_modes_z": tune.choice([8, 12, 16]), 
        "wall_modes_r": tune.choice([4, 6]), 
        "latent_channels": tune.choice([8, 16, 24]), 
        "n_layers": 3, # tune.choice([3, 4, 5]),
        "padding": 4, #tune.choice([0, 4]), 
        "decoder_layers": tune.choice([1, 2]), 
        "decoder_layer_size": tune.choice([16, 32]), 
        "learning_rate": tune.loguniform(1e-4, 5e-3), 
        "weight_decay": tune.loguniform(1e-8, 1e-4), 
        "batch_size": tune.choice([8, 16, 32])
    }
    if variant == "data":
        space.update({key: 0.0 for key in PHYSICS_WEIGHT_KEYS})
    elif variant == "physics":
        space.update({
            key: tune.loguniform(1.0e-4, 1.0e-1)
            for key in PHYSICS_WEIGHT_KEYS
        })
    else:
        raise ValueError(f"Unknown variant {variant!r}.")
    return space

MODEL_IDS = {"data": "fno_data", "physics": "fno_physics"}
MODEL_ID = MODEL_IDS["physics"]

def make_trainer(config, context, pfr, wall, shape, variant="physics"):
    config = dict(config)
    if variant == "data":
        config.update({key: 0.0 for key in PHYSICS_WEIGHT_KEYS})
    elif variant != "physics":
        raise ValueError(f"Unknown variant {variant!r}.")
    physics_active = any(
        float(config.get(key, 0.0)) > 0.0 for key in PHYSICS_WEIGHT_KEYS
    )
    cache = InformerCache(context.device)
    def adapt(batch, device, dtype):
        batch = {key: value.to(device=device, dtype=dtype) for key, value in batch.items()}
        return (batch["pfr_x"], batch["wall_conditions"]), {"pfr": batch["pfr_y"], "wall": batch["wall_y"]}, batch
    def forward(model, inputs, batch, compute_physics=True):
        prediction = model(*inputs)
        if compute_physics and (physics_active or not model.training):
            batch["physics_losses"] = physics_losses(
                prediction, batch, pfr, wall, cache
            )
        else:
            zero = prediction["pfr"].new_zeros(())
            batch["physics_losses"] = {name: zero for name in PHYSICS_TERMS}
        return prediction
    def metric(p, t, batch):
        pp, tt = physical_predictions(p, pfr, wall), physical_predictions(t, pfr, wall)
        return tuple(torch.cat([v.flatten(1) for v in values], dim=1) for values in (pp,tt))
    terms = [
        LossTerm("normalized_relative_l2_loss", lambda p, t, _b: coupled_normalized_relative_l2(p, t)),
        LossTerm(
            "normalized_relative_l2",
            lambda p, t, _b: coupled_normalized_relative_l2(p, t),
            weight=0.0,
        ),
    ]
    for stem in PHYSICS_TERMS:
        terms.append(LossTerm(f"{stem}_loss", lambda p,t,b,n=stem: b["physics_losses"][n],
                              float(config[f"{stem}_weight"]), physics=True))
    return OperatorTrainer(lambda cfg: model_from_config(cfg,pfr,wall,context.device), config,
        batch_adapter=adapt, forward_adapter=forward, loss_terms=terms, metric_adapter=metric,
        checkpoint_metric="normalized_relative_l2",
        checkpoint_metadata={"pfr_normalizer": pfr.state_dict(), "wall_normalizer": wall.state_dict(),
                             "shape": list(shape), "pdes": EXPECTED_PDES})

def evaluate_pfr_heat_reference_residuals(
    data,
    pfr_normalizer,
    wall_normalizer,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, float]:
    """Compute discrete PDE and BC residuals of held-out reference BVP fields on the shared stencil."""
    cache = InformerCache(device)
    totals = dict.fromkeys(PHYSICS_TERMS, 0.0)
    total_cases = 0
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=max(1, int(batch_size))):
            moved = {
                key: value.to(device=device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            ref_prediction = {"pfr": moved["pfr_y"], "wall": moved["wall_y"]}
            losses = physics_losses(ref_prediction, moved, pfr_normalizer, wall_normalizer, cache)
            n = int(moved["pfr_y"].shape[0])
            for key in totals:
                totals[key] += float(losses[key].detach().cpu()) * n
            total_cases += n
    if total_cases == 0:
        return {}
    ref_species = totals["species_pde"] / total_cases
    ref_gas = totals["gas_energy_pde"] / total_cases
    ref_solid = totals["wall_energy_pde"] / total_cases
    ref_bc = totals["boundary"] / total_cases
    return {
        "reference_species_pde_loss": ref_species,
        "reference_gas_energy_pde_loss": ref_gas,
        "reference_wall_energy_pde_loss": ref_solid,
        "reference_boundary_loss": ref_bc,
        "reference_shared_pde_residual_mse": (ref_species + ref_gas + ref_solid) / 3.0,
        "reference_shared_bc_residual_mse": ref_bc,
    }


def evaluate_run(trainer, data, context, pfr, wall, cases=2):
    metrics_acc = CoupledPFRHeatMetrics()
    stored = {name: [] for name in ("pfr_reference", "pfr_prediction", "wall_reference", "wall_prediction", "z", "r")}
    model = trainer.model.to(context.device).eval()
    timer = ForwardTimer(context.device)
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=EVALUATION_BATCH_SIZE):
            prediction = timer(model, batch["pfr_x"].to(context.device), batch["wall_conditions"].to(context.device))
            pp = tuple(v.cpu() for v in physical_predictions(prediction, pfr, wall))
            tt = physical_predictions({"pfr": batch["pfr_y"], "wall": batch["wall_y"]}, pfr, wall)
            pred = torch.cat((pp[0], pp[1][:,None]), dim=1)
            ref = torch.cat((tt[0], tt[1][:,None]), dim=1)
            metrics_acc.update(
                pfr_physical_pred=pred,
                pfr_physical_ref=ref,
                wall_physical_pred=pp[2][:, None],
                wall_physical_ref=tt[2][:, None],
                pfr_norm_pred=prediction["pfr"].detach().cpu(),
                pfr_norm_ref=batch["pfr_y"].detach().cpu(),
                wall_norm_pred=prediction["wall"].detach().cpu(),
                wall_norm_ref=batch["wall_y"].detach().cpu(),
            )
            count = max(0,min(cases-len(stored["z"]), len(ref)))
            for i in range(count):
                for key,value in (("pfr_reference",ref),("pfr_prediction",pred),("wall_reference",tt[2][:,None]),
                                  ("wall_prediction",pp[2][:,None]),("z",batch["z"]),("r",batch["r"])):
                    stored[key].append(value[i].numpy())
    metrics = metrics_acc.compute()
    diagnostics = trainer.evaluate_losses(data, context)
    metrics.update({k: v for k,v in diagnostics.items() if k.endswith("_loss")})
    if all(k in metrics for k in ("species_pde_loss", "gas_energy_pde_loss", "wall_energy_pde_loss")):
        metrics["shared_pde_residual_mse"] = (
            float(metrics["species_pde_loss"])
            + float(metrics["gas_energy_pde_loss"])
            + float(metrics["wall_energy_pde_loss"])
        ) / 3.0
    if "boundary_loss" in metrics:
        metrics["shared_bc_residual_mse"] = float(metrics["boundary_loss"])
    metrics.update(
        evaluate_pfr_heat_reference_residuals(
            data, pfr, wall, context.device, batch_size=int(trainer.config["batch_size"])
        )
    )
    return EvaluationOutcome(metrics, {**{k: np.asarray(v) for k,v in stored.items()},
        "case_ids": np.arange(len(stored["z"])), "pfr_labels": np.asarray(PFR_OUTPUTS), "wall_labels": np.asarray(WALL_OUTPUTS)}, timer.seconds)


def main():
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)
    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        pfr, wall, shape = fit_training_normalizers(args.data_dir, split_max_cases(args, "train"))
    dataset_factory = split_factory(args, pfr, wall, shape)

    def experiment(variant):
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config,context: make_trainer(
                config,context,pfr,wall,shape,variant=variant
            ),
            search_space=search_space(variant),
            evaluate=lambda trainer,data,context: evaluate_run(
                trainer,data,context,pfr,wall,args.plot_cases
            ),
            tune_metric="best_valid_normalized_relative_l2",
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant), prep_timings=prep.timings)

if __name__ == "__main__":
    main()
