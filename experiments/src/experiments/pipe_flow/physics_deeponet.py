"""Tune and train data-only or physics-informed PhysicsNeMo pipe-flow DeepONets."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from physicsnemo.models.mlp.fully_connected import FullyConnected
from physicsnemo.sym.eq.phy_informer import PhysicsInformer
from ray import tune
from torch import nn
from torch.utils.data import DataLoader

from chem_operator.experiments import (
    DEFAULT_EVALUATION_BATCH_SIZE,
    EvaluationOutcome,
    ForwardTimer,
    LossTerm,
    OperatorExperiment,
    OperatorTrainer,
    StreamingMultiFieldMetrics,
    TimingRecorder,
    parse_operator_args,
    reader_split,
    run_operator,
    split_max_cases,
)
from chem_operator.models import relative_l2_loss
from experiments.pipe_flow.common import PROBLEM
from experiments.pipe_flow.dataset_generator import (
    HagenPoiseuille,
    hagen_poiseuille_velocity,
)
from experiments.pipe_flow.physics_data import (
    BRANCH_NAMES,
    Normalization,
    PhysicsPipeDataset,
    PipeCases,
    fit_physics_normalization,
    load_physics_split,
    raw_split,
    steady_pipe_shared_residuals,
)

MODEL_IDS = {"data": "physics_deeponet_data", "physics": "physics_deeponet_physics"}
PHYSICS_WEIGHT_RANGE = (1.0e-4, 1.0e-1)


class DeepONet(nn.Module):
    """PhysicsNeMo branch/trunk MLPs with a scalar DeepONet product."""

    def __init__(
        self,
        *,
        width: int,
        depth: int,
        latent_width: int,
        activation: str,
    ) -> None:
        super().__init__()
        options = {
            "layer_size": width,
            "out_features": latent_width,
            "num_layers": depth,
            "activation_fn": activation,
        }
        self.branch = FullyConnected(in_features=len(BRANCH_NAMES), **options)
        self.trunk = FullyConnected(in_features=1, **options)
        self.bias = nn.Parameter(torch.zeros(1))

    def points(
        self,
        branch: torch.Tensor,
        coordinates: torch.Tensor,
        radius: torch.Tensor,
        case_index: torch.Tensor,
    ) -> torch.Tensor:
        branch_latent = self.branch(branch)[case_index]
        case_radius = radius.reshape(-1, 1)[case_index]
        relative_coordinate = 2.0 * coordinates / case_radius - 1.0
        trunk_latent = self.trunk(relative_coordinate)
        return (branch_latent * trunk_latent).sum(dim=-1, keepdim=True) + self.bias

    def forward(
        self,
        branch: torch.Tensor,
        coordinates: torch.Tensor,
        radius: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, n_points = coordinates.shape[:2]
        case_index = torch.arange(batch_size, device=branch.device).repeat_interleave(
            n_points
        )
        values = self.points(
            branch,
            coordinates.reshape(-1, 1),
            radius,
            case_index,
        )
        return values.reshape(batch_size, n_points, 1)


def model_from_config(config: Mapping[str, Any], device: torch.device) -> DeepONet:
    return DeepONet(
        width=int(config["width"]),
        depth=int(config["depth"]),
        latent_width=int(config["latent_width"]),
        activation=str(config["activation"]),
    ).to(device)


def search_space(variant: str = "physics") -> dict[str, Any]:
    space = {
        "width": tune.choice([64, 128]),
        "depth": tune.choice([2, 3]),
        "latent_width": tune.choice([16, 32]),
        "activation": tune.choice(["gelu", "tanh"]),
        "learning_rate": tune.loguniform(1.0e-4, 3.0e-3),
        "weight_decay": tune.loguniform(1.0e-8, 1.0e-4),
        "batch_size": tune.choice([64, 128, 256]),
    }
    if variant == "data":
        space["pde_weight"] = 0.0
    elif variant == "physics":
        space["pde_weight"] = tune.loguniform(*PHYSICS_WEIGHT_RANGE)
    else:
        raise ValueError(f"Unknown variant {variant!r}.")
    return space


def physics_mse(
    model: DeepONet,
    physics: PhysicsInformer,
    branch: torch.Tensor,
    coordinates: torch.Tensor,
    radius: torch.Tensor,
    viscosity: torch.Tensor,
    pressure_gradient: torch.Tensor,
    statistics: Normalization,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized predictions and a dimensionless residual MSE."""

    batch_size, n_points = coordinates.shape[:2]
    point_coordinates = coordinates.reshape(-1, 1).detach().clone()
    point_coordinates.requires_grad_(True)
    case_index = torch.arange(batch_size, device=branch.device).repeat_interleave(
        n_points
    )
    prediction_normalized = model.points(
        branch, point_coordinates, radius, case_index
    )
    velocity = (
        prediction_normalized * statistics.velocity_std.to(branch.device)
        + statistics.velocity_mean.to(branch.device)
    )
    point_radius = radius[case_index]
    point_viscosity = viscosity[case_index]
    point_gradient = pressure_gradient[case_index]
    residual = physics.forward(
        {
            "coordinates": point_coordinates,
            "x": point_coordinates,
            "velocity": velocity,
            "dynamic_viscosity": point_viscosity,
            "pressure_gradient": point_gradient,
        }
    )["momentum"]
    residual_scale = (point_gradient.abs() * point_radius).clamp_min(1.0e-12)
    return (
        prediction_normalized.reshape(batch_size, n_points, 1),
        (residual / residual_scale).square().mean(),
    )


def verify_exact_residual() -> None:
    coordinate = torch.linspace(0.0, 1.0e-3, 32, dtype=torch.float64).reshape(-1, 1)
    coordinate.requires_grad_(True)
    viscosity = torch.full_like(coordinate, 1.0e-3)
    gradient = torch.full_like(coordinate, -80.0)
    velocity = hagen_poiseuille_velocity(
        coordinate,
        radius=1.0e-3,
        dynamic_viscosity=viscosity,
        pressure_gradient=gradient,
    )
    physics = PhysicsInformer(["momentum"], HagenPoiseuille(), "autodiff")
    residual = physics.forward(
        {
            "coordinates": coordinate,
            "x": coordinate,
            "velocity": velocity,
            "dynamic_viscosity": viscosity,
            "pressure_gradient": gradient,
        }
    )["momentum"]
    if float(residual.detach().abs().max()) > 1.0e-10:
        raise RuntimeError("PhysicsInformer failed the exact-profile residual check.")

def make_trainer(config, context, statistics):
    physics = PhysicsInformer(required_outputs=["momentum"], equations=HagenPoiseuille(),
                              grad_method="autodiff",device=str(context.device))
    def adapt(batch, device, dtype):
        batch = {k: v.to(device=device,dtype=dtype) for k,v in batch.items()}
        return (batch["branch"],batch["coordinates"],batch["radius"]),batch["y"],batch
    def forward(model, inputs, batch, compute_physics=True):
        if compute_physics and (float(config.get("pde_weight",0)) > 0 or not model.training):
            prediction,residual = physics_mse(model,physics,*inputs,batch["viscosity"],batch["pressure_gradient"],statistics)
        else:
            prediction = model(*inputs)
            residual = prediction.new_zeros(())
        batch["pde_loss"] = residual
        return prediction
    def physical(value):
        return value * statistics.velocity_std.to(value.device) + statistics.velocity_mean.to(value.device)
    return OperatorTrainer(lambda cfg: model_from_config(cfg,context.device),config,
        batch_adapter=adapt,forward_adapter=forward,validation_requires_grad=True,
        loss_terms=[LossTerm("normalized_mse_loss",lambda p,t,b: torch.nn.functional.mse_loss(p,t)),
                    LossTerm("normalized_relative_l2",lambda p,t,b: relative_l2_loss(p,t,eps=1.0e-8),weight=0.0),
                    LossTerm("pde_loss",lambda p,t,b: b["pde_loss"],float(config.get("pde_weight",0)),physics=True)],
        metric_adapter=lambda p,t,b: (physical(p),physical(t)), checkpoint_metric="normalized_relative_l2",
        checkpoint_metadata={"normalizer": {name: getattr(statistics,name).cpu() for name in
                            ("branch_mean","branch_std","velocity_mean","velocity_std")},
                             "pde_name": "HagenPoiseuille", "branch_names": list(BRANCH_NAMES)})


def evaluate_run(trainer,data,context,statistics,cases=3):
    scores = StreamingMultiFieldMetrics(("velocity",), channel_axis=-1)
    stored = {k: [] for k in ("reference","prediction","coordinates")}
    model_res_sums: dict[str, float] = {}
    ref_res_sums: dict[str, float] = {}
    total_cases = 0
    model = trainer.model.to(context.device).eval()
    timer = ForwardTimer(context.device)
    with torch.no_grad():
        for batch in DataLoader(data,batch_size=DEFAULT_EVALUATION_BATCH_SIZE):
            # Only shared FD diagnostics require a uniform grid; training uses autodiff.
            radial = batch["coordinates"][:, :, 0]
            differences = radial[:, 1:] - radial[:, :-1]
            if radial.shape[-1] < 3 or torch.any(differences <= 0.0) or not torch.allclose(
                differences, differences[:, :1].expand_as(differences), rtol=1.0e-4, atol=1.0e-7
            ):
                raise ValueError("Shared steady-pipe residual requires a strictly increasing uniform radial grid.")
            normalized = timer(model,batch["branch"].to(context.device),batch["coordinates"].to(context.device),batch["radius"].to(context.device)).cpu()
            prediction = normalized * statistics.velocity_std + statistics.velocity_mean
            scores.update(prediction,batch["reference"],normalized_prediction=normalized,normalized_target=batch["y"])
            n = int(prediction.shape[0])
            model_res = steady_pipe_shared_residuals(
                prediction,
                batch["coordinates"],
                batch["radius"],
                batch["viscosity"],
                batch["pressure_gradient"],
            )
            ref_res = steady_pipe_shared_residuals(
                batch["reference"],
                batch["coordinates"],
                batch["radius"],
                batch["viscosity"],
                batch["pressure_gradient"],
            )
            for key, val in model_res.items():
                model_res_sums[key] = model_res_sums.get(key, 0.0) + float(val) * n
            for key, val in ref_res.items():
                ref_key = f"reference_{key}"
                ref_res_sums[ref_key] = ref_res_sums.get(ref_key, 0.0) + float(val) * n
            total_cases += n
            take = max(0,min(cases-len(stored["reference"]),len(prediction)))
            for i in range(take):
                stored["prediction"].append(prediction[i].numpy())
                stored["reference"].append(batch["reference"][i].numpy())
                stored["coordinates"].append(batch["coordinates"][i].numpy())
    diagnostics = trainer.evaluate_losses(data, context)
    metrics = {**scores.compute(), "pde_loss": diagnostics["pde_loss"]}
    if total_cases > 0:
        for key, total in model_res_sums.items():
            metrics[key] = total / total_cases
        for key, total in ref_res_sums.items():
            metrics[key] = total / total_cases
    return EvaluationOutcome(metrics,
        {**{k: np.asarray(v) for k,v in stored.items()},"case_ids": np.arange(len(stored["reference"])),"labels": np.asarray(["velocity"])},timer.seconds)


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)

    verify_exact_residual()
    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        statistics = fit_physics_normalization(
            load_physics_split(args.data_dir, "train", split_max_cases(args, "train")))

    def dataset_factory(split: str, cache: bool):
        return reader_split(
            lambda: raw_split(args.data_dir, split, max_cases=split_max_cases(args, split), preload=cache),
            lambda reader: PhysicsPipeDataset(PipeCases(reader), statistics),
            cache=cache,
        )

    def experiment(variant: str) -> OperatorExperiment:
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config, run_context: make_trainer(
                dict(config, pde_weight=0.0) if variant == "data" else config, run_context, statistics
            ),
            search_space=search_space(variant),
            evaluate=lambda trainer, data, run_context: evaluate_run(trainer, data, run_context, statistics, args.plot_cases),
            tune_metric="best_valid_normalized_relative_l2",
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant), prep_timings=prep.timings)


if __name__ == "__main__":
    main()
