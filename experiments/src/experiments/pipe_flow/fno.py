"""Tune and train data-only or physics-informed NeuralOperator pipe-flow FNOs."""

from __future__ import annotations

from collections.abc import Mapping
import time
from typing import Any

import torch
from neuralop.models import FNO
from ray import tune
from torch import nn
from torch.utils.data import Dataset

from chem_operator.experiments import (
    LossTerm,
    OperatorExperiment,
    OperatorTrainer,
    evaluate_fields,
    parse_operator_args,
    reader_split,
    run_operator,
    split_max_cases,
)
from chem_operator.models import relative_l2_loss
from experiments.pipe_flow.common import FIELDS, PROBLEM
from experiments.pipe_flow.physics_data import (
    BRANCH_NAMES,
    Normalization,
    PipeCases,
    fit_physics_normalization,
    load_physics_split,
    raw_split,
)


MODEL_IDS = {"data": "fno_data", "physics": "fno_physics"}


class PipeFNODataset(Dataset):
    """Broadcast normalized controls over each case's radial profile.

    ``cases`` is any sequence of :func:`case_tensors` rows: :class:`PipeCases`
    over an open reader, or :class:`PipeData`.
    """

    def __init__(self, cases, statistics: Normalization) -> None:
        self.cases = cases
        self.statistics = statistics

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        case = self.cases[index]
        statistics = self.statistics
        target = case["target"]
        if target.ndim != 2 or target.shape[-1] != 1:
            raise ValueError("Pipe FNO data must contain velocity profiles.")
        points = target.shape[0]
        if points < 3 or case["coordinates"].shape != (points, 1):
            raise ValueError("Pipe FNO requires aligned radial grids of at least 3 points.")
        if case["branch"].shape != (len(BRANCH_NAMES),):
            raise ValueError("Pipe controls do not match the FNO input channels.")
        branch = (case["branch"] - statistics.branch_mean) / statistics.branch_std
        radius = case["radius"].reshape(())
        viscosity = case["viscosity"].reshape(())
        pressure_gradient = case["pressure_gradient"].reshape(())
        radial = case["coordinates"][:, 0]
        spacing = radial[1:] - radial[:-1]
        if (
            not torch.isfinite(radial).all()
            or not torch.isfinite(target).all()
            or not torch.isfinite(branch).all()
            or not torch.isfinite(pressure_gradient)
            or radius <= 0
            or viscosity <= 0
            or not torch.all(spacing > 0)
            or not torch.allclose(spacing, spacing[:1].expand_as(spacing), rtol=1e-4, atol=0)
            or not torch.isclose(radial[0], radial.new_zeros(()), atol=1e-8)
            or not torch.isclose(radial[-1], radius, rtol=1e-5, atol=1e-8)
        ):
            raise ValueError("Pipe FNO requires a finite, uniform centerline-to-wall grid.")
        target_normalized = (target - statistics.velocity_mean) / statistics.velocity_std
        return {
            "x": branch[:, None].expand(-1, points),
            "y": target_normalized.transpose(0, 1).contiguous(),
            "r": radial,
            "radius": radius,
            "viscosity": viscosity,
            "pressure_gradient": pressure_gradient,
        }

    def denormalize_output(self, output: torch.Tensor) -> torch.Tensor:
        if output.shape[-2] != 1:
            raise ValueError("Pipe FNO output must have one velocity channel.")
        return (
            output * self.statistics.velocity_std.to(output.device)
            + self.statistics.velocity_mean.to(output.device)
        )


def model_from_config(config: Mapping[str, Any], device: torch.device) -> FNO:
    return FNO(
        n_modes=(int(config["modes"]),),
        in_channels=len(BRANCH_NAMES),
        out_channels=1,
        hidden_channels=int(config["hidden_channels"]),
        n_layers=int(config["n_layers"]),
        positional_embedding="grid",
    ).to(device)


def search_space(variant: str = "physics") -> dict[str, Any]:
    space = {
        "modes": tune.choice([8, 16, 32]),
        "hidden_channels": tune.choice([16, 32]),
        "n_layers": tune.choice([3, 4, 5]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([64, 128, 256]),
    }
    if variant == "data":
        space.update(pde_weight=0.0, boundary_weight=0.0)
    elif variant == "physics":
        space.update(pde_weight=tune.loguniform(1e-4, 1e-1), boundary_weight=tune.loguniform(1e-4, 1e-1))
    else:
        raise ValueError(f"Unknown variant {variant!r}.")
    return space


def physics_losses(
    prediction: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    statistics: Normalization,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dimensionless Hagen–Poiseuille momentum and boundary MSEs."""
    if prediction.ndim != 3 or prediction.shape[1] != 1 or prediction.shape[-1] < 3:
        raise ValueError("Physics loss requires a full radial velocity profile.")
    velocity = (
        prediction[:, 0] * statistics.velocity_std.to(prediction.device)
        + statistics.velocity_mean.to(prediction.device)
    )
    radial = batch["r"]
    radius = batch["radius"]
    viscosity = batch["viscosity"]
    gradient = batch["pressure_gradient"]
    spacing = (radial[:, 1] - radial[:, 0])[:, None]
    first = (velocity[:, 2:] - velocity[:, :-2]) / (2 * spacing)
    second = (
        velocity[:, 2:] - 2 * velocity[:, 1:-1] + velocity[:, :-2]
    ) / spacing.square()
    residual = (
        viscosity[:, None] * (radial[:, 1:-1] * second + first)
        - gradient[:, None] * radial[:, 1:-1]
    )
    force_scale = (gradient.abs() * radius).clamp_min(1e-8)
    pde_loss = (residual / force_scale[:, None]).square().mean()

    speed_scale = (
        gradient.abs() * radius.square() / (4 * viscosity)
    ).clamp_min(1e-8)
    center_gradient = (
        -3 * velocity[:, 0] + 4 * velocity[:, 1] - velocity[:, 2]
    ) / (2 * spacing[:, 0])
    center_loss = (center_gradient * radius / speed_scale).square().mean()
    wall_loss = (velocity[:, -1] / speed_scale).square().mean()
    return pde_loss, 0.5 * (center_loss + wall_loss)


def make_trainer(
    config: Mapping[str, Any], context: Any, statistics: Normalization
) -> OperatorTrainer:
    pde_weight = float(config.get("pde_weight", 0.0))
    boundary_weight = float(config.get("boundary_weight", 0.0))

    def pde(prediction: torch.Tensor, _target: torch.Tensor, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return physics_losses(prediction, batch, statistics)[0]

    def boundary(prediction: torch.Tensor, _target: torch.Tensor, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return physics_losses(prediction, batch, statistics)[1]

    def physical_metrics(prediction: torch.Tensor, target: torch.Tensor, _batch: Any):
        scale = statistics.velocity_std.to(prediction.device)
        offset = statistics.velocity_mean.to(prediction.device)
        return prediction * scale + offset, target * scale + offset

    return OperatorTrainer(
        lambda values: model_from_config(values, context.device),
        config,
        loss_terms=(
            LossTerm("normalized_mse_loss", lambda prediction, target, _: nn.functional.mse_loss(prediction, target)),
            LossTerm(
                "normalized_relative_l2",
                lambda prediction, target, _: relative_l2_loss(prediction, target, eps=1.0e-8),
                weight=0.0,
            ),
            LossTerm("pde_loss", pde, pde_weight, physics=True),
            LossTerm("boundary_loss", boundary, boundary_weight, physics=True),
        ),
        metric_adapter=physical_metrics,
        checkpoint_metric="normalized_relative_l2",
        checkpoint_metadata={
            "normalizer": {
                name: getattr(statistics, name).cpu()
                for name in ("branch_mean", "branch_std", "velocity_mean", "velocity_std")
            },
            "input_channels": list(BRANCH_NAMES),
            "output_channels": list(FIELDS),
            "pde_name": "HagenPoiseuille",
        },
    )


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)

    prep_started = time.perf_counter()
    training = load_physics_split(args.data_dir, "train", split_max_cases(args, "train"))
    statistics = fit_physics_normalization(training)
    prep_timings = {"normalizer_seconds": time.perf_counter() - prep_started}

    def dataset_factory(split: str, cache: bool):
        return reader_split(
            lambda: raw_split(args.data_dir, split, max_cases=split_max_cases(args, split), preload=cache),
            lambda reader: PipeFNODataset(PipeCases(reader), statistics),
            cache=cache,
        )

    def experiment(variant: str) -> OperatorExperiment:
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config, run_context: make_trainer(config, run_context, statistics),
            search_space=search_space(variant),
            evaluate=lambda trainer, data, run_context: evaluate_fields(
                trainer, data, run_context,
                labels=FIELDS, coordinate_names=("r",), cases=args.plot_cases,
                extra_metrics=lambda trained, held_out, ctx: {
                    key: value for key, value in trained.evaluate_losses(held_out, ctx).items()
                    if key in ("pde_loss", "boundary_loss")
                },
            ),
            tune_metric="best_valid_normalized_relative_l2",
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant), prep_timings=prep_timings)


if __name__ == "__main__":
    main()
