"""Shared problem specification and data preparation."""

from __future__ import annotations
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any
import torch
from torch.utils.data import Dataset
from chem_operator.datasets import ChemOperatorDataset
from experiments.paths import problem_paths
from chem_operator.normalization import ZScoreNormalizer
from chem_operator.experiments import (
    OperatorProblem,
    StreamingMultiFieldMetrics,
    StreamingRegressionMetrics,
    parse_operator_args,
    reader_split,
)
from chem_operator.models import relative_l2_loss
PROBLEM_ID = "pfr_heat"
CHECKPOINT = "coupled_fno.pt"

PFR_INPUTS = (
    "inlet_flow_a", "inlet_concentration_a", "inlet_temperature",
    "outer_temperature",
)
PFR_OUTPUTS = ("F_A", "F_B", "F_C", "T_gas")
WALL_CONDITIONS = ("outer_temperature",)
WALL_GAS = "wall_T_gas"
WALL_OUTPUTS = ("T_solid",)
# Order matters: fno.physics_losses and InformerCache index these by position.
PHYSICS_CONSTANTS = (
    "inlet_flow_a", "inlet_concentration_a", "inlet_temperature",
    "outer_temperature", "volumetric_heat_transfer", "wall_aspect_ratio_sq",
    "interface_biot", "inner_radius", "outer_radius",
    "flow_scale", "temperature_scale",
)
EXPECTED_PDES = {"reactor": "PlugFlowReactor", "solid": "CylindricalWall"}

TUNE_SAMPLES = 15
# Default for --tune-epochs; final training runs 2 x --tune-epochs unless --epochs is given.
TUNE_EPOCHS = 60
EVALUATION_BATCH_SIZE = 4
HISTORY_KEYS = (
    "data_loss", "species_loss", "gas_loss", "solid_loss", "bc_loss",
    "total_loss", "valid_normalized_relative_l2", "valid_relative_l2",
    "valid_species_loss", "valid_gas_loss", "valid_solid_loss", "valid_bc_loss",
)

PROBLEM = OperatorProblem(
    problem_id=PROBLEM_ID,
    fields=PFR_OUTPUTS + WALL_OUTPUTS,
    channels={"pfr": list(PFR_OUTPUTS), "wall": list(WALL_OUTPUTS)},
    units={"F_A": "mol/s", "F_B": "mol/s", "F_C": "mol/s", "T_gas": "K", "T_solid": "K"},
    coordinates={"pfr": ["z"], "wall": ["z", "r"]},
    protocol="operator-cartesian-v1",
    tune_epochs=TUNE_EPOCHS,
    samples=TUNE_SAMPLES,
    **problem_paths("pfr_heat"),
)

def raw_dataset(
    data_dir: Path, split: str, *, preload: bool = False, max_cases: int | None = None,
) -> ChemOperatorDataset:
    return ChemOperatorDataset(
        data_dir / f"{PROBLEM_ID}_{split}.h5",
        task="field_map", coordinate_name="z",
        input_fields=("F", "T_gas", "T_solid"),
        output_fields=("F", "T_gas", "T_solid"),
        constant_inputs=PHYSICS_CONSTANTS, n_steps_input=1,
        dtype=torch.float32, preload=preload, max_cases=max_cases,
    )


def complete_field(sample: Mapping[str, Any], name: str) -> torch.Tensor:
    return torch.cat((sample["input_fields"][name], sample["output_fields"][name]))


def coordinate(sample: Mapping[str, Any], name: str) -> torch.Tensor:
    first = sample["input_coordinates"][name].reshape(-1)
    second = sample["output_coordinates"][name].reshape(-1)
    if name == "z":
        return torch.cat((first, second))
    if first.shape != second.shape or not torch.equal(first, second):
        raise ValueError(f"Coordinate {name!r} changes within a steady case.")
    return first


def uniform_spacing(values: torch.Tensor, name: str) -> float:
    if values.ndim != 1 or values.numel() < 5:
        raise ValueError(f"{name} needs at least five 1D points.")
    differences = values[1:] - values[:-1]
    if torch.any(differences <= 0) or not torch.allclose(
        differences, differences[0].expand_as(differences), rtol=1e-5, atol=1e-7
    ):
        raise ValueError(f"{name} must be strictly increasing and uniform.")
    return float(differences[0])


def validate_sample(
    sample: Mapping[str, Any], expected: tuple[int, int] | None = None
) -> tuple[int, int]:
    metadata = sample.get("metadata", {})
    if metadata.get("physicsnemo_pdes") != EXPECTED_PDES:
        raise ValueError("Dataset PDE provenance does not match the coupled model.")
    if tuple(metadata.get("species", ())) != ("A", "B", "C"):
        raise ValueError("Species metadata must be ordered as A, B, C.")
    missing = [n for n in PHYSICS_CONSTANTS if n not in sample["constant_inputs"]]
    if missing:
        raise KeyError(f"Missing constants: {', '.join(missing)}")
    z, r = coordinate(sample, "z"), coordinate(sample, "r")
    uniform_spacing(z, "z")
    uniform_spacing(r, "r")
    shape = (z.numel(), r.numel())
    shapes = {
        "F": tuple(complete_field(sample, "F").shape),
        "T_gas": tuple(complete_field(sample, "T_gas").shape),
        "T_solid": tuple(complete_field(sample, "T_solid").shape),
    }
    wanted = {"F": (shape[0], 3), "T_gas": (shape[0],), "T_solid": shape}
    if shapes != wanted:
        raise ValueError(f"Invalid coupled field shapes {shapes}; expected {wanted}.")
    if expected is not None and shape != expected:
        raise ValueError(f"Expected grid {expected}, received {shape}.")
    return shape


class Moments:
    def __init__(self) -> None:
        self.count = 0
        self.total = torch.tensor(0.0, dtype=torch.float64)
        self.squares = torch.tensor(0.0, dtype=torch.float64)

    def update(self, value: torch.Tensor) -> None:
        value = torch.as_tensor(value, dtype=torch.float64).reshape(-1)
        self.count += value.numel()
        self.total += value.sum()
        self.squares += value.square().sum()

    def result(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.count:
            raise RuntimeError("Cannot normalize an empty field.")
        mean = self.total / self.count
        variance = (self.squares / self.count - mean.square()).clamp_min(0)
        return mean.float(), variance.sqrt().float()


def make_normalizer(
    moments: Mapping[str, Moments], outputs: Sequence[str], inputs: Sequence[str]
) -> ZScoreNormalizer:
    pairs = {name: value.result() for name, value in moments.items()}
    return ZScoreNormalizer(
        {
            "mean": {name: value[0] for name, value in pairs.items()},
            "std": {name: value[1] for name, value in pairs.items()},
            "mean_delta": {name: torch.tensor(0.0) for name in outputs},
            "std_delta": {name: torch.tensor(1.0) for name in outputs},
        }, outputs, inputs,
    )


def fit_normalizers(
    dataset: ChemOperatorDataset,
) -> tuple[ZScoreNormalizer, ZScoreNormalizer, tuple[int, int]]:
    pfr_moments = {name: Moments() for name in PFR_INPUTS + PFR_OUTPUTS}
    wall_moments = {
        name: Moments()
        for name in (WALL_GAS,) + WALL_CONDITIONS + WALL_OUTPUTS
    }
    shape = None
    for index in range(len(dataset)):
        sample = dataset[index]
        current = validate_sample(sample, shape)
        shape = shape or current
        values = sample["constant_inputs"]
        flows, gas, solid = (
            complete_field(sample, "F"), complete_field(sample, "T_gas"),
            complete_field(sample, "T_solid"),
        )
        for name in PFR_INPUTS:
            pfr_moments[name].update(values[name])
        for channel, name in enumerate(PFR_OUTPUTS[:3]):
            pfr_moments[name].update(flows[:, channel])
        pfr_moments["T_gas"].update(gas)
        wall_moments[WALL_GAS].update(gas)
        for name in WALL_CONDITIONS:
            wall_moments[name].update(values[name])
        wall_moments["T_solid"].update(solid)
    if shape is None:
        raise RuntimeError("Training dataset is empty.")
    return (
        make_normalizer(pfr_moments, PFR_OUTPUTS, PFR_INPUTS),
        make_normalizer(
            wall_moments, WALL_OUTPUTS, (WALL_GAS,) + WALL_CONDITIONS
        ),
        shape,
    )


class CoupledPFRHeatDataset(Dataset):
    """Normalized, lazy coupled view of a PFR-heat HDF5 split."""

    def __init__(self, dataset, pfr_normalizer, wall_normalizer, shape):
        self.dataset = dataset
        self.pfr_normalizer = pfr_normalizer
        self.wall_normalizer = wall_normalizer
        self.shape = tuple(shape)
        for index in range(len(dataset)):
            validate_sample(dataset[index], self.shape)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        n_z, n_r = self.shape
        constants = sample["constant_inputs"]
        flows = complete_field(sample, "F")
        gas = complete_field(sample, "T_gas")
        solid = complete_field(sample, "T_solid")
        pfr_x = torch.stack([
            self.pfr_normalizer.normalize(constants[name], name).expand(n_z)
            for name in PFR_INPUTS
        ])
        pfr_branch = torch.stack([
            self.pfr_normalizer.normalize(constants[name], name).reshape(())
            for name in PFR_INPUTS
        ])
        pfr_y = torch.stack([
            self.pfr_normalizer.normalize(value, name)
            for name, value in zip(
                PFR_OUTPUTS, (flows[:, 0], flows[:, 1], flows[:, 2], gas),
                strict=True,
            )
        ])
        wall_conditions = torch.stack([
            self.wall_normalizer.normalize(constants[name], name).expand(n_z, n_r)
            for name in WALL_CONDITIONS
        ])
        return {
            "pfr_x": pfr_x, "pfr_branch": pfr_branch, "pfr_y": pfr_y,
            "wall_conditions": wall_conditions,
            "wall_y": self.wall_normalizer.normalize(solid, "T_solid").unsqueeze(0),
            "z": coordinate(sample, "z"), "r": coordinate(sample, "r"),
            "physics_constants": torch.stack([
                constants[name].reshape(()) for name in PHYSICS_CONSTANTS
            ]),
        }


def fit_training_normalizers(
    data_dir: Path, max_cases: int | None = None,
) -> tuple[ZScoreNormalizer, ZScoreNormalizer, tuple[int, int]]:
    """Fit both normalizers on the first ``max_cases`` training cases."""
    raw = raw_dataset(Path(data_dir), "train", max_cases=max_cases)
    try:
        return fit_normalizers(raw)
    finally:
        raw.close()


def open_split(data_dir, split, pfr_normalizer, wall_normalizer, shape, *,
               max_cases=None, cache=False):
    """Open one split's first ``max_cases`` cases as a coupled dataset (a context manager)."""
    return reader_split(
        lambda: raw_dataset(Path(data_dir), split, preload=cache, max_cases=max_cases),
        lambda raw: CoupledPFRHeatDataset(raw, pfr_normalizer, wall_normalizer, shape),
        cache=cache,
    )


def split_factory(args, pfr_normalizer, wall_normalizer, shape):
    """Return the run's ``open_split(split, cache)``; ``run_operator`` resolves ``--data-cache``."""
    def factory(split, cache):
        return open_split(args.data_dir, split, pfr_normalizer, wall_normalizer, shape,
                          max_cases=args.max_cases, cache=cache)

    return factory


def parse_args(parser=None):
    return parse_operator_args(PROBLEM, parser=parser)


def coupled_normalized_relative_l2(
    prediction: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    *,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Domain-balanced mean per-case normalized relative L2 across PFR and wall.

    Weights the 1D reactor domain (``F_A, F_B, F_C, T_gas``) and 2D cylindrical
    wall domain (``T_solid``) equally (matching ``supervised_loss``) so that the
    radial grid count ``n_r`` does not dominate the combined scalar.
    """
    pfr_err = relative_l2_loss(prediction["pfr"], target["pfr"], eps=eps)
    wall_err = relative_l2_loss(prediction["wall"], target["wall"], eps=eps)
    return 0.5 * (pfr_err + wall_err)


class CoupledPFRHeatMetrics:
    """Streaming float64 physical and normalized metrics for coupled PFR-heat runs."""

    def __init__(self, *, eps: float = 1.0e-8) -> None:
        self._eps = float(eps)
        self._pooled = StreamingRegressionMetrics()
        self._pfr = StreamingMultiFieldMetrics(PFR_OUTPUTS, channel_axis=1, eps=self._eps)
        self._wall = StreamingMultiFieldMetrics(WALL_OUTPUTS, channel_axis=1, eps=self._eps)

    def update(
        self,
        *,
        pfr_physical_pred: torch.Tensor,
        pfr_physical_ref: torch.Tensor,
        wall_physical_pred: torch.Tensor,
        wall_physical_ref: torch.Tensor,
        pfr_norm_pred: torch.Tensor,
        pfr_norm_ref: torch.Tensor,
        wall_norm_pred: torch.Tensor,
        wall_norm_ref: torch.Tensor,
    ) -> None:
        if pfr_physical_pred.ndim < 2 or wall_physical_pred.ndim < 2:
            raise ValueError(
                "Coupled PFR-heat physical tensors must include batch and channel axes."
            )
        if pfr_physical_pred.shape[0] != wall_physical_pred.shape[0]:
            raise ValueError(
                f"PFR batch size ({pfr_physical_pred.shape[0]}) does not match "
                f"wall batch size ({wall_physical_pred.shape[0]})."
            )
        if pfr_physical_ref.shape[0] != wall_physical_ref.shape[0]:
            raise ValueError(
                f"PFR reference batch size ({pfr_physical_ref.shape[0]}) does not match "
                f"wall reference batch size ({wall_physical_ref.shape[0]})."
            )
        pfr_stage = StreamingMultiFieldMetrics(PFR_OUTPUTS, channel_axis=1, eps=self._eps)
        wall_stage = StreamingMultiFieldMetrics(WALL_OUTPUTS, channel_axis=1, eps=self._eps)
        pooled_stage = StreamingRegressionMetrics()
        pfr_stage.update(
            pfr_physical_pred,
            pfr_physical_ref,
            normalized_prediction=pfr_norm_pred,
            normalized_target=pfr_norm_ref,
        )
        wall_stage.update(
            wall_physical_pred,
            wall_physical_ref,
            normalized_prediction=wall_norm_pred,
            normalized_target=wall_norm_ref,
        )
        pooled_pred = torch.cat(
            (
                pfr_physical_pred.detach().to(device="cpu", dtype=torch.float64).flatten(1),
                wall_physical_pred.detach().to(device="cpu", dtype=torch.float64).flatten(1),
            ),
            dim=1,
        )
        pooled_ref = torch.cat(
            (
                pfr_physical_ref.detach().to(device="cpu", dtype=torch.float64).flatten(1),
                wall_physical_ref.detach().to(device="cpu", dtype=torch.float64).flatten(1),
            ),
            dim=1,
        )
        pooled_stage.update(pooled_pred, pooled_ref)
        self._pfr.merge(pfr_stage)
        self._wall.merge(wall_stage)
        self._pooled.merge(pooled_stage)

    def compute(self) -> dict[str, float]:
        scores = self._pooled.compute()
        scores["pooled_physical_relative_l2"] = scores["relative_l2"]
        pfr_scores = self._pfr.compute()
        wall_scores = self._wall.compute()
        for name in PFR_OUTPUTS:
            for key in ("rmse", "relative_l2", "max_absolute_error"):
                scores[f"{name}/{key}"] = pfr_scores[f"{name}/{key}"]
            scores[f"normalized_relative_l2_{name}"] = pfr_scores[
                f"normalized_relative_l2_{name}"
            ]
        for name in WALL_OUTPUTS:
            for key in ("rmse", "relative_l2", "max_absolute_error"):
                scores[f"{name}/{key}"] = wall_scores[f"{name}/{key}"]
            scores[f"normalized_relative_l2_{name}"] = wall_scores[
                f"normalized_relative_l2_{name}"
            ]
        scores["pfr_normalized_relative_l2"] = pfr_scores["normalized_relative_l2"]
        scores["wall_normalized_relative_l2"] = wall_scores["normalized_relative_l2"]
        scores["normalized_relative_l2"] = 0.5 * (
            pfr_scores["normalized_relative_l2"] + wall_scores["normalized_relative_l2"]
        )
        return scores
