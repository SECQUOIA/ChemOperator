"""Tune and train data-only or physics-informed NeuralOperator pipe-flow FNOs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from neuralop.models import FNO
from ray import tune
from torch.utils.data import DataLoader, Dataset

from chem_operator.experiments import (
    EvaluationOutcome,
    LossTerm,
    OperatorExperiment,
    OperatorTrainer,
    TimingRecorder,
    evaluate_fields,
    parse_operator_args,
    reader_split,
    relative_l2_loss_term,
    run_operator,
    split_max_cases,
)
from experiments.pipe_flow.common import FIELDS, PROBLEM
from experiments.pipe_flow.physics_data import (
    BRANCH_NAMES,
    Normalization,
    PipeCases,
    fit_physics_normalization,
    load_physics_split,
    raw_split,
    steady_pipe_shared_residuals,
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
    shared = steady_pipe_shared_residuals(
        velocity,
        batch["r"],
        batch["radius"],
        batch["viscosity"],
        batch["pressure_gradient"],
    )
    return shared["shared_pde_residual_mse"], shared["shared_bc_residual_mse"]


def steady_pipe_fno_physics_metrics(
    trained: OperatorTrainer,
    held_out: Dataset,
    ctx: Any,
    statistics: Normalization,
) -> dict[str, float]:
    """Return held-out PDE/BC losses alongside shared-stencil model and reference residuals."""
    losses = trained.evaluate_losses(held_out, ctx)
    metrics: dict[str, float] = {
        key: float(value)
        for key, value in losses.items()
        if key in ("pde_loss", "boundary_loss")
    }
    model = trained.model.to(ctx.device).eval()
    batch_size = int(trained.config["batch_size"])
    model_sums: dict[str, float] = {}
    ref_sums: dict[str, float] = {}
    total_cases = 0
    with torch.no_grad():
        for batch in DataLoader(held_out, batch_size=batch_size):
            x_in = batch["x"].to(device=ctx.device, dtype=ctx.dtype)
            pred_norm = model(x_in)
            scale = statistics.velocity_std.to(device=ctx.device, dtype=pred_norm.dtype)
            offset = statistics.velocity_mean.to(device=ctx.device, dtype=pred_norm.dtype)
            pred_phys = pred_norm[:, 0] * scale + offset
            ref_phys = batch["y"].to(device=ctx.device, dtype=pred_norm.dtype)[:, 0] * scale + offset
            n = int(pred_phys.shape[0])
            model_res = steady_pipe_shared_residuals(
                pred_phys, batch["r"], batch["radius"], batch["viscosity"], batch["pressure_gradient"]
            )
            ref_res = steady_pipe_shared_residuals(
                ref_phys, batch["r"], batch["radius"], batch["viscosity"], batch["pressure_gradient"]
            )
            for key, val in model_res.items():
                model_sums[key] = model_sums.get(key, 0.0) + float(val.detach().cpu()) * n
            for key, val in ref_res.items():
                ref_key = f"reference_{key}"
                ref_sums[ref_key] = ref_sums.get(ref_key, 0.0) + float(val.detach().cpu()) * n
            total_cases += n
    if total_cases > 0:
        for key, total in model_sums.items():
            metrics[key] = total / total_cases
        for key, total in ref_sums.items():
            metrics[key] = total / total_cases
    return metrics


def make_trainer(
    config: Mapping[str, Any],
    context: Any,
    statistics: Normalization,
    build_model: Callable[[Mapping[str, Any]], torch.nn.Module] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> OperatorTrainer:
    """Trainer for any model mapping the FNO inputs to ``[batch, 1, points]`` profiles.

    ``build_model`` defaults to this script's FNO; ``extra_metadata`` joins the
    checkpoint metadata.
    """
    pde_weight = float(config.get("pde_weight", 0.0))
    boundary_weight = float(config.get("boundary_weight", 0.0))
    physics_active = pde_weight > 0 or boundary_weight > 0

    def forward(model: torch.nn.Module, inputs: torch.Tensor, batch: dict[str, torch.Tensor],
                compute_physics: bool = True) -> torch.Tensor:
        """Compute both residuals in one call; training skips them when both weights are 0."""
        prediction = model(inputs)
        if compute_physics and (physics_active or not model.training):
            batch["pde_loss"], batch["boundary_loss"] = physics_losses(prediction, batch, statistics)
        else:
            batch["pde_loss"] = batch["boundary_loss"] = prediction.new_zeros(())
        return prediction

    def physical_metrics(prediction: torch.Tensor, target: torch.Tensor, _batch: Any):
        scale = statistics.velocity_std.to(prediction.device)
        offset = statistics.velocity_mean.to(prediction.device)
        return prediction * scale + offset, target * scale + offset

    return OperatorTrainer(
        build_model or (lambda values: model_from_config(values, context.device)),
        config,
        loss_terms=(
            LossTerm("normalized_relative_l2_loss", relative_l2_loss_term),
            LossTerm("normalized_relative_l2", relative_l2_loss_term, weight=0.0),
            LossTerm("pde_loss", lambda _p, _t, batch: batch["pde_loss"], pde_weight, physics=True),
            LossTerm("boundary_loss", lambda _p, _t, batch: batch["boundary_loss"], boundary_weight,
                     physics=True),
        ),
        forward_adapter=forward,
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
            **(extra_metadata or {}),
        },
    )


def evaluate_profiles(
    trainer: OperatorTrainer, data: Dataset, context: Any, statistics: Normalization, cases: int
) -> EvaluationOutcome:
    """Test metrics, plotted cases and shared residuals of a :func:`make_trainer` model."""
    return evaluate_fields(
        trainer, data, context, labels=FIELDS, coordinate_names=("r",), cases=cases,
        extra_metrics=lambda trained, held_out, ctx: steady_pipe_fno_physics_metrics(
            trained, held_out, ctx, statistics
        ),
    )


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)

    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        training = load_physics_split(args.data_dir, "train", split_max_cases(args, "train"))
        statistics = fit_physics_normalization(training)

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
            evaluate=lambda trainer, data, run_context: evaluate_profiles(
                trainer, data, run_context, statistics, args.plot_cases
            ),
            tune_metric="best_valid_normalized_relative_l2",
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant), prep_timings=prep.timings)


if __name__ == "__main__":
    main()
