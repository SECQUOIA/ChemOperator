"""Pipe-flow cases shared by the physics-informed DeepONet and FNO scripts.

Both scripts read each case's velocity profile and constants from an open
``ChemOperatorDataset`` (:func:`raw_split`) through :class:`PipeCases`. The
normalization is fit once on the selected training cases with
:func:`load_physics_split`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch.utils.data import Dataset

from chem_operator.datasets import ChemOperatorDataset
from experiments.pipe_flow.common import CONSTANTS, PROBLEM_ID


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

    def normalized(self, statistics: Normalization) -> "PipeData":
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
    data_dir: Path, split: str, *, max_cases: int | None = None, preload: bool = False,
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


class PhysicsPipeDataset(Dataset):
    """Normalized physics-DeepONet samples, one per case.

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
        return {
            "branch": (case["branch"] - statistics.branch_mean) / statistics.branch_std,
            "coordinates": case["coordinates"],
            "radius": case["radius"],
            "viscosity": case["viscosity"],
            "pressure_gradient": case["pressure_gradient"],
            "y": (case["target"] - statistics.velocity_mean) / statistics.velocity_std,
            "reference": case["target"],
        }


def steady_pipe_shared_residuals(
    velocity: torch.Tensor,
    radial: torch.Tensor,
    radius: torch.Tensor,
    viscosity: torch.Tensor,
    pressure_gradient: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute dimensionless steady Hagen-Poiseuille PDE and BC MSEs on a shared FD stencil.

    Accepts physical ``velocity`` of shape ``[batch, nr]`` (or ``[batch, nr, 1]`` /
    ``[batch, 1, nr]``), uniform centerline-to-wall ``radial`` coordinates of shape
    ``[batch, nr]`` (or ``[batch, nr, 1]``), and per-case ``radius``, ``viscosity``,
    and ``pressure_gradient`` scalars of shape ``[batch]`` (or ``[batch, 1]``).
    Returns scalar tensors for ``shared_pde_residual_mse``,
    ``shared_centerline_residual_mse``, ``shared_wall_residual_mse``, and
    ``shared_bc_residual_mse``.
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

    diffs = rad[:, 1:] - rad[:, :-1]
    if torch.any(diffs <= 0.0) or not torch.allclose(
        diffs, diffs[:, :1].expand_as(diffs), rtol=1.0e-4, atol=1.0e-7
    ):
        raise ValueError("Shared steady-pipe residual requires a strictly increasing uniform radial grid.")

    spacing = diffs[:, :1]
    first = (vel[:, 2:] - vel[:, :-2]) / (2.0 * spacing)
    second = (vel[:, 2:] - 2.0 * vel[:, 1:-1] + vel[:, :-2]) / spacing.square()
    residual = mu[:, None] * (rad[:, 1:-1] * second + first) - dpdz[:, None] * rad[:, 1:-1]
    force_scale = (dpdz.abs() * r_pipe).clamp_min(1.0e-8)
    pde_mse = (residual / force_scale[:, None]).square().mean()

    speed_scale = (dpdz.abs() * r_pipe.square() / (4.0 * mu)).clamp_min(1.0e-8)
    center_gradient = (-3.0 * vel[:, 0] + 4.0 * vel[:, 1] - vel[:, 2]) / (2.0 * spacing[:, 0])
    center_mse = (center_gradient * r_pipe / speed_scale).square().mean()
    wall_mse = (vel[:, -1] / speed_scale).square().mean()
    bc_mse = 0.5 * (center_mse + wall_mse)
    return {
        "shared_pde_residual_mse": pde_mse,
        "shared_centerline_residual_mse": center_mse,
        "shared_wall_residual_mse": wall_mse,
        "shared_bc_residual_mse": bc_mse,
    }
