"""Pipe-flow cases, datasets, trainer and evaluation shared by the steady pipe scripts.

Every script reads each case's velocity profile and constants from an open
``ChemOperatorDataset`` (:func:`raw_split`) through :class:`PipeCases`. The
normalization is fit once on the selected training cases with
:func:`load_physics_split`. ``fno``, ``physics_fno``, ``physics_deeponet`` and
``physics_pod_deeponet`` predict whole profiles from :class:`PipeProfileDataset`,
train through :func:`profile_trainer` and score the PDE with PhysicsInformer
(:func:`steady_pipe_shared_residuals`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from physicsnemo.sym.eq.phy_informer import PhysicsInformer
from torch.utils.data import DataLoader, Dataset

from chem_operator.datasets import ChemOperatorDataset
from chem_operator.experiments import (
    EvaluationOutcome,
    LossTerm,
    OperatorTrainer,
    evaluate_fields,
    relative_l2_loss_term,
)
from experiments.pipe_flow.common import CONSTANTS, FIELDS, PROBLEM_ID
from experiments.pipe_flow.dataset_generator import HagenPoiseuille

BRANCH_NAMES = CONSTANTS
ALL_CONSTANTS = BRANCH_NAMES + ("density", "pressure_gradient")
CASE_TENSORS = ("branch", "coordinates", "radius", "viscosity", "pressure_gradient", "target")


@dataclass(frozen=True)
class Normalization:
    branch_mean: torch.Tensor
    branch_std: torch.Tensor
    velocity_mean: torch.Tensor
    velocity_std: torch.Tensor


@dataclass(frozen=True)
class PipeData:
    """Cases stacked along the first axis; indexing returns one case's tensors."""

    branch: torch.Tensor
    coordinates: torch.Tensor
    radius: torch.Tensor
    viscosity: torch.Tensor
    pressure_gradient: torch.Tensor
    target: torch.Tensor
    target_normalized: torch.Tensor | None = None

    def normalized(self, statistics: Normalization) -> PipeData:
        return replace(
            self,
            branch=(self.branch - statistics.branch_mean)
            / statistics.branch_std,
            target_normalized=(self.target - statistics.velocity_mean)
            / statistics.velocity_std,
        )

    def __len__(self) -> int:
        return len(self.branch)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name)[index] for name in CASE_TENSORS}


def raw_split(
    data_dir: Path, split: str, max_cases: int | None = None, preload: bool = False,
) -> ChemOperatorDataset:
    """Open one split's velocity profiles and constants, one sample per case."""
    torch.set_default_device("cpu")
    return ChemOperatorDataset(
        data_dir / f"{PROBLEM_ID}_{split}.h5",
        task="operator_cartesian",
        coordinate_name="r",
        input_fields=("velocity",),
        output_fields=("velocity",),
        constant_inputs=ALL_CONSTANTS,
        n_steps_input=1,
        n_steps_output=1,
        dtype=torch.float32,
        preload=preload,
        max_cases=max_cases,
    )


def case_tensors(sample) -> dict[str, torch.Tensor]:
    """Return one raw sample's physical tensors, shaped as one row of :class:`PipeData`."""
    constants = sample["constant_inputs"]
    return {
        "branch": torch.stack([constants[name] for name in BRANCH_NAMES]),
        "coordinates": torch.cat(
            (sample["input_coordinates"]["r"], sample["output_coordinates"]["r"])
        ).reshape(-1, 1),
        "radius": constants["radius"].reshape(1),
        "viscosity": constants["dynamic_viscosity"].reshape(1),
        "pressure_gradient": constants["pressure_gradient"].reshape(1),
        "target": torch.cat(
            (sample["input_fields"]["velocity"], sample["output_fields"]["velocity"])
        ).reshape(-1, 1),
    }


class PipeCases(Dataset):
    """Read each case's physical tensors from an open pipe-flow reader."""

    def __init__(self, reader: ChemOperatorDataset) -> None:
        self.reader = reader

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return case_tensors(self.reader[index])


def load_physics_split(data_dir: Path, split: str, maximum: int | None) -> PipeData:
    """Read the first ``maximum`` cases of a split into stacked tensors."""
    reader = raw_split(data_dir, split, max_cases=maximum)
    try:
        rows = [case_tensors(reader[index]) for index in range(len(reader))]
    finally:
        reader.close()
    return PipeData(**{name: torch.stack([row[name] for row in rows]) for name in CASE_TENSORS})


def fit_physics_normalization(data: PipeData) -> Normalization:
    return Normalization(
        branch_mean=data.branch.mean(dim=0),
        branch_std=data.branch.std(dim=0, unbiased=False).clamp_min(1.0e-8),
        velocity_mean=data.target.mean(),
        velocity_std=data.target.std(unbiased=False).clamp_min(1.0e-8),
    )


_INFORMERS: dict[tuple[int, str], PhysicsInformer] = {}


def steady_pipe_informer(points: int, device: torch.device | str) -> PhysicsInformer:
    """Return the meshless-FD PhysicsInformer for a uniform ``points``-node grid on ``x = r / R``.

    The informer is built once per grid size and device: its spacing,
    ``1 / (points - 1)``, is fixed at construction.
    """
    key = (int(points), str(device))
    if key not in _INFORMERS:
        _INFORMERS[key] = PhysicsInformer(
            required_outputs=["momentum"],
            equations=HagenPoiseuille(),
            grad_method="meshless_finite_difference",
            fd_dx=1.0 / (key[0] - 1),
            device=key[1],
        )
    return _INFORMERS[key]


def steady_pipe_shared_residuals(
    velocity: torch.Tensor,
    radial: torch.Tensor,
    radius: torch.Tensor,
    viscosity: torch.Tensor,
    pressure_gradient: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute dimensionless steady Hagen-Poiseuille PDE and BC MSEs on a shared stencil.

    Accepts physical ``velocity`` of shape ``[batch, nr]`` (or ``[batch, nr, 1]`` /
    ``[batch, 1, nr]``), uniform centerline-to-wall ``radial`` coordinates of shape
    ``[batch, nr]`` (or ``[batch, nr, 1]``), and per-case ``radius``, ``viscosity``,
    and ``pressure_gradient`` scalars of shape ``[batch]`` (or ``[batch, 1]``).
    With ``x = r / R`` and velocity divided by its centerline value, the PDE term
    is :class:`HagenPoiseuille`'s momentum residual at the interior nodes, from
    PhysicsInformer's meshless finite differences, as in the transient pipe. The
    centerline gradient and wall velocity form the boundary term. Callers validate
    the grid (:class:`PipeProfileDataset` does), keeping data-dependent checks out
    of the training loss. Returns scalar tensors for ``shared_pde_residual_mse_v2``,
    ``shared_centerline_residual_mse``, ``shared_wall_residual_mse``, and
    ``shared_bc_residual_mse``. The v2 PDE key distinguishes this equation from
    the historical quarter-scaled residual in saved runs.
    """
    if velocity.ndim == 3 and velocity.shape[1] == 1:
        vel = velocity[:, 0, :]
    elif velocity.ndim == 3 and velocity.shape[-1] == 1:
        vel = velocity[:, :, 0]
    elif velocity.ndim == 2:
        vel = velocity
    else:
        raise ValueError(
            "Expected physical velocity with shape [batch, nr], [batch, 1, nr], or [batch, nr, 1]; "
            f"got {tuple(velocity.shape)}."
        )
    if radial.ndim == 3 and radial.shape[-1] == 1:
        rad = radial[:, :, 0]
    elif radial.ndim == 2:
        rad = radial
    else:
        raise ValueError(f"Expected radial grid [batch, nr] or [batch, nr, 1]; got {tuple(radial.shape)}.")
    if vel.shape != rad.shape or vel.shape[-1] < 3:
        raise ValueError("Shared steady-pipe residual requires matching [batch, nr] with nr >= 3.")

    rad = rad.to(device=vel.device, dtype=vel.dtype)
    r_pipe = radius.reshape(-1).to(device=vel.device, dtype=vel.dtype)
    mu = viscosity.reshape(-1).to(device=vel.device, dtype=vel.dtype)
    dpdz = pressure_gradient.reshape(-1).to(device=vel.device, dtype=vel.dtype)

    # The centerline velocity -G R^2 / (4 mu) keeps its sign, so the scaled profile is 1 - x^2.
    # A fixed speed floor would change the amplitude required by the -4*x forcing.
    centerline_velocity = -dpdz * r_pipe.square() / (4.0 * mu)
    scaled = vel / centerline_velocity[:, None]
    x = rad / r_pipe[:, None]
    points = vel.shape[-1]
    residual = steady_pipe_informer(points, vel.device).forward({
        "velocity": scaled[:, 1:-1],
        "velocity>>x::1": scaled[:, 2:],
        "velocity>>x::-1": scaled[:, :-2],
        "x": x[:, 1:-1],
    })["momentum"]
    pde_mse = residual.square().mean()

    center_gradient = (-3.0 * scaled[:, 0] + 4.0 * scaled[:, 1] - scaled[:, 2]) * ((points - 1) / 2.0)
    center_mse = center_gradient.square().mean()
    wall_mse = scaled[:, -1].square().mean()
    bc_mse = 0.5 * (center_mse + wall_mse)
    return {
        "shared_pde_residual_mse_v2": pde_mse,
        "shared_centerline_residual_mse": center_mse,
        "shared_wall_residual_mse": wall_mse,
        "shared_bc_residual_mse": bc_mse,
    }


class PipeProfileDataset(Dataset):
    """Broadcast normalized controls over each case's radial profile.

    The input of every :func:`profile_trainer` model. ``cases`` is any sequence
    of :func:`case_tensors` rows: :class:`PipeCases` over an open reader, or
    :class:`PipeData`.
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
            raise ValueError("Pipe profile data must contain velocity profiles.")
        points = target.shape[0]
        if points < 3 or case["coordinates"].shape != (points, 1):
            raise ValueError("Pipe profiles require aligned radial grids of at least 3 points.")
        if case["branch"].shape != (len(BRANCH_NAMES),):
            raise ValueError("Pipe controls do not match the model input channels.")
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
            raise ValueError("Pipe profiles require a finite, uniform centerline-to-wall grid.")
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
            raise ValueError("Pipe profile output must have one velocity channel.")
        return (
            output * self.statistics.velocity_std.to(output.device)
            + self.statistics.velocity_mean.to(output.device)
        )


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
    return shared["shared_pde_residual_mse_v2"], shared["shared_bc_residual_mse"]


def steady_pipe_physics_metrics(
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


def profile_trainer(
    config: Mapping[str, Any],
    statistics: Normalization,
    build_model: Callable[[Mapping[str, Any]], torch.nn.Module],
    extra_metadata: Mapping[str, Any] | None = None,
) -> OperatorTrainer:
    """Trainer for a model that maps :class:`PipeProfileDataset` inputs to ``[batch, 1, points]``.

    The data loss is the per-case normalized relative L2. The physics terms
    come from one :func:`physics_losses` call per batch; training skips it when
    both weights are 0. ``extra_metadata`` joins the checkpoint metadata.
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
        build_model,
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
    """Test metrics, plotted cases and shared residuals of a :func:`profile_trainer` model."""
    return evaluate_fields(
        trainer, data, context, labels=FIELDS, coordinate_names=("r",), cases=cases,
        extra_metrics=lambda trained, held_out, ctx: steady_pipe_physics_metrics(
            trained, held_out, ctx, statistics
        ),
    )
