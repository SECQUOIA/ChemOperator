"""Shared problem specification and data preparation."""

from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import numpy as np
from physicsnemo.sym.eq.pde import PDE
from physicsnemo.sym.eq.phy_informer import PhysicsInformer
import torch
from ray import tune
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from chem_operator.models import DeepONetTrainingConfig, relative_l2_loss
from chem_operator.datasets import ChemOperatorDataset, TargetTransformConfig
from experiments.paths import problem_paths
from chem_operator.models import FNOAdapter, FNOChannel, fit_fno_zscore_normalizer, fit_zscore_normalizer
from chem_operator.models import PhysicsNeMoDeepONet, PhysicsNeMoPODDeepONet, PODTransform, fit_incremental_pod_dataset
from chem_operator.normalization import ZScoreNormalizer, normalizer_from_state_dict
from experiments.pipe_flow_transient.dataset_generator import TransientHagenPoiseuille
from chem_operator.experiments import (
    ForwardTimer,
    OperatorExperiment,
    OperatorProblem,
    OperatorTrainer,
    EvaluationOutcome,
    LossTerm,
    StreamingMultiFieldMetrics,
    StreamingRegressionMetrics,
    ValidationHook,
    reader_split,
    run_operator,
    split_max_cases
)

FIELD_NAMES = ("velocity",)
MODEL_CONSTANT_NAMES = (
    "radius",
    "length",
    "dynamic_viscosity",
    "pressure_drop",
)
PHYSICS_CONSTANT_NAMES = (
    "radius", "length", "dynamic_viscosity", "pressure_drop", "density",
)
INPUT_CHANNELS = tuple(
    FNOChannel(name, "constant", name) for name in MODEL_CONSTANT_NAMES
)
OUTPUT_CHANNELS = (FNOChannel("velocity", "field", "velocity"),)
PROBLEM_ID = "pipe_flow_transient"

# One tuning budget shared by every rollout and field script; final training runs
# 2 x --tune-epochs unless --epochs is given.
TUNE_EPOCHS = 20
NUM_SAMPLES = 15

PROBLEM = OperatorProblem(
    problem_id=PROBLEM_ID,
    fields=FIELD_NAMES,
    units={"velocity": "m/s"},
    coordinates=("t", "r"),
    protocol="operator-cartesian-v1",
    tune_epochs=TUNE_EPOCHS,
    samples=NUM_SAMPLES,
    **problem_paths("pipe_flow_transient"),
)
# Rollout models predict one step at a time. Their test scores cover teacher-forced
# steps (``one_step_*``) and recursive rollouts of whole trajectories.
ROLLOUT_PROTOCOL = "rollout-one-step-v1"
# Every rollout model keeps the epoch, and ranks tuning trials, by its recursive
# full-horizon validation error (see :func:`rollout_validation`).
ROLLOUT_SELECTION_METRIC = "rollout_normalized_relative_l2"
ROLLOUT_TUNE_METRIC = f"best_valid_{ROLLOUT_SELECTION_METRIC}"
# A diverged validation rollout scores this: its trial ranks last, and training
# still keeps an epoch (the cap is finite).
ROLLOUT_ERROR_CAP = 1.0e30

PDE_REGISTRY: dict[str, type[PDE]] = {
    TransientHagenPoiseuille.__name__: TransientHagenPoiseuille,
}


CONSTANT_NAMES = MODEL_CONSTANT_NAMES
ROLLOUT_CONSTANT_NAMES = PHYSICS_CONSTANT_NAMES
# Custom datasets may vary pipe length, which determines the forcing.
BRANCH_CONSTANT_NAMES = ROLLOUT_CONSTANT_NAMES


class PhysicsFNOAdapter(FNOAdapter):
    """Add PDE provenance and dimensional constants to an FNO sample."""

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Build from physical_item directly so each lazy HDF5 case is read once.
        physical = self.physical_item(index)
        metadata = physical.get("metadata", {})
        if "physicsnemo_pde" not in metadata:
            raise KeyError(
                "Dataset metadata is missing required 'physicsnemo_pde'."
            )
        parameters = metadata.get("params", {})
        try:
            physics_constants = torch.stack(
                [
                    torch.as_tensor(parameters[name], dtype=physical["x"].dtype)
                    .reshape(())
                    for name in PHYSICS_CONSTANT_NAMES
                ]
            )
        except KeyError as exc:
            raise KeyError(
                f"Dataset metadata params are missing physics constant "
                f"{exc.args[0]!r}."
            ) from exc
        model_input = torch.stack(
            [
                self.normalizer.normalize(physical["x"][channel], definition.label)
                for channel, definition in enumerate(self.input_channels)
            ]
        )
        target = torch.stack(
            [
                self.normalizer.normalize(physical["y"][channel], definition.label)
                for channel, definition in enumerate(self.output_channels)
            ]
        )
        return {
            "x": model_input,
            "y": target,
            **{name: physical[name] for name in self.coordinate_names},
            "physics_constants": physics_constants,
            "physicsnemo_pde": str(metadata["physicsnemo_pde"]),
        }


def raw_dataset(
    data_dir: Path, split: str, *, preload: bool = False, max_cases: int | None = None,
) -> ChemOperatorDataset:
    """Open one complete transient trajectory per case (the first ``max_cases`` cases)."""
    return ChemOperatorDataset(
        data_dir / f"{PROBLEM_ID}_{split}.h5",
        task="operator_cartesian",
        coordinate_name="t",
        input_fields=FIELD_NAMES,
        output_fields=FIELD_NAMES,
        constant_inputs=PHYSICS_CONSTANT_NAMES,
        n_steps_input=1,
        n_steps_output=1,
        dtype=torch.float32,
        preload=preload,
        max_cases=max_cases,
    )


def dataset_pde_name(
    dataset: ChemOperatorDataset,
    maximum: int | None = None,
) -> str:
    """Return the single supported PDE declared by a dataset subset."""
    count = len(dataset) if maximum is None else min(len(dataset), maximum)
    if count == 0:
        raise RuntimeError("Cannot resolve a PDE from an empty dataset.")
    names: set[str] = set()
    for index in range(count):
        metadata = dataset[index].get("metadata", {})
        try:
            names.add(str(metadata["physicsnemo_pde"]))
        except KeyError as exc:
            raise KeyError(
                "Dataset metadata is missing required 'physicsnemo_pde'."
            ) from exc
    if len(names) != 1:
        raise ValueError(
            "Dataset trajectories must declare exactly one physicsnemo_pde; "
            f"found {sorted(names)}."
        )
    name = names.pop()
    if name not in PDE_REGISTRY:
        raise ValueError(
            f"Unsupported metadata physicsnemo_pde {name!r}; "
            f"supported values are {sorted(PDE_REGISTRY)}."
        )
    return name


def field_adapter(dataset: ChemOperatorDataset, normalizer: ZScoreNormalizer) -> PhysicsFNOAdapter:
    """View an open raw split as physics-aware FNO samples."""
    return PhysicsFNOAdapter(
        dataset,
        normalizer,
        input_channels=INPUT_CHANNELS,
        output_channels=OUTPUT_CHANNELS,
        coordinate_names=("t", "r"),
    )


def open_field_split(
    data_dir: Path,
    split: str,
    normalizer: ZScoreNormalizer,
    *,
    max_cases: int | None = None,
    cache: bool = False,
):
    """Open one split's first ``max_cases`` trajectories as FNO samples (a context manager)."""
    return reader_split(
        lambda: raw_dataset(data_dir, split, preload=cache, max_cases=max_cases),
        lambda raw: field_adapter(raw, normalizer),
        cache=cache,
    )


def field_split_factory(args, normalizer: ZScoreNormalizer):
    """Return the field runs' ``open_split(split, cache)``; ``run_operator`` resolves ``--data-cache``."""
    def factory(split, cache):
        return open_field_split(args.data_dir, split, normalizer,
                                max_cases=split_max_cases(args, split), cache=cache)

    return factory


def fit_normalizer(data_dir: Path, max_cases: int | None = None) -> ZScoreNormalizer:
    """Fit preprocessing statistics on the first ``max_cases`` training trajectories."""
    dataset = raw_dataset(data_dir, "train", max_cases=max_cases)
    try:
        dataset_pde_name(dataset, 1)
        return fit_fno_zscore_normalizer(dataset, INPUT_CHANNELS, OUTPUT_CHANNELS)
    finally:
        dataset.close()


def adapter_radial_spacing(dataset: PhysicsFNOAdapter) -> float:
    """Return the first case's validated dimensionless radial spacing.

    Every training/evaluation batch is checked again by :func:`physics_losses`,
    avoiding a separate eager pass through a large lazy HDF5 split.
    """
    if len(dataset) == 0:
        raise RuntimeError("Cannot determine grid spacing from an empty adapter.")
    sample = dataset[0]
    radius = sample["physics_constants"][0]
    x = sample["r"] / radius
    differences = x[1:] - x[:-1]
    if not torch.allclose(
        differences,
        differences[0].expand_as(differences),
        rtol=1.0e-5,
        atol=1.0e-7,
    ):
        raise ValueError("Physics-informed FNO requires a uniform radial grid.")
    return float(differences[0])


def training_pde_name(data_dir: Path) -> str:
    """Resolve the governing PDE from the generated training data."""
    dataset = raw_dataset(data_dir, "train")
    try:
        return dataset_pde_name(dataset, 1)
    finally:
        dataset.close()

def rollout_raw_dataset(
    data_dir: Path, split: str, *, full_trajectory: bool = False, preload: bool = False,
    max_cases: int | None = None,
) -> ChemOperatorDataset:
    """Read adjacent profile pairs or full trajectories for rollout scoring.

    Each case yields many one-step pairs, so ``preload`` avoids re-reading a
    case once per pair; full trajectories are one sample per case. Only the
    first ``max_cases`` trajectories are read, so the pairs all come from them.
    """
    return ChemOperatorDataset(
        data_dir / f"{PROBLEM_ID}_{split}.h5",
        task="operator_cartesian" if full_trajectory else "rollout",
        coordinate_name="t",
        input_fields=FIELD_NAMES,
        output_fields=FIELD_NAMES,
        constant_inputs=ROLLOUT_CONSTANT_NAMES,
        n_steps_input=1,
        n_steps_output=1,
        dtype=torch.float32,
        preload=preload,
        max_cases=max_cases,
    )


def rollout_constants(sample: Mapping[str, Any]) -> torch.Tensor:
    return torch.stack([
        sample["constant_inputs"][name].reshape(()) for name in ROLLOUT_CONSTANT_NAMES
    ])


def fourier_times(t_now: torch.Tensor, t_next: torch.Tensor, constants: torch.Tensor):
    radius, _, viscosity, _, density = constants.unbind(dim=-1)
    scale = (viscosity / density) / radius.square()
    return t_now * scale, (t_next - t_now) * scale


def rollout_branch(normalizer: ZScoreNormalizer, velocity: torch.Tensor, constants: torch.Tensor,
                   t_now: torch.Tensor, t_next: torch.Tensor) -> torch.Tensor:
    """Return a rollout model's branch input for one step from physical values.

    Concatenates the normalized current profile, the normalized case constants,
    and the Fourier time and step. Leading axes are batch axes.
    """
    profile = normalizer.normalize(velocity, "velocity")
    parameters = torch.stack([
        normalizer.normalize(constants[..., index], name)
        for index, name in enumerate(BRANCH_CONSTANT_NAMES)
    ], dim=-1)
    tau, dtau = fourier_times(t_now, t_next, constants)
    return torch.cat((profile, parameters, tau.unsqueeze(-1), dtau.unsqueeze(-1)), dim=-1)


class RolloutAdapter(Dataset):
    """Normalize adjacent radial profiles and retain physical metadata."""

    def __init__(self, dataset: ChemOperatorDataset, normalizer: ZScoreNormalizer, n_radial: int):
        self.dataset = dataset
        self.normalizer = normalizer
        self.n_radial = n_radial

    def __len__(self) -> int:
        return len(self.dataset)

    def branch(self, velocity: torch.Tensor, constants: torch.Tensor,
               t_now: torch.Tensor, t_next: torch.Tensor) -> torch.Tensor:
        return rollout_branch(self.normalizer, velocity, constants, t_now, t_next)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.dataset[index]
        current = sample["input_fields"]["velocity"][0]
        following = sample["output_fields"]["velocity"][0]
        radius_grid = sample["output_coordinates"]["r"]
        if current.numel() != self.n_radial or following.numel() != self.n_radial or radius_grid.numel() != self.n_radial:
            raise ValueError("Rollout sample radial resolution differs from training resolution.")
        t_now = sample["input_coordinates"]["t"][0]
        t_next = sample["output_coordinates"]["t"][0]
        if t_next <= t_now:
            raise ValueError("Rollout times must increase.")
        constants = rollout_constants(sample)
        radius_fraction = radius_grid / constants[0]
        if not torch.all(radius_fraction[1:] > radius_fraction[:-1]):
            raise ValueError("Radial coordinates must increase.")
        target = self.normalizer.normalize(following, "velocity")
        return {
            "branch": self.branch(current, constants, t_now, t_next),
            "x": radius_fraction,
            "y": target,
            "target": target,
            "current": current,
            "t_now": t_now,
            "t_next": t_next,
            "r": radius_grid,
            "constants": constants,
            "physicsnemo_pde": str(sample["metadata"]["physicsnemo_pde"]),
        }


ROLLOUT_TARGETS = ("state", "delta")


class RolloutTarget:
    """Convert between a rollout model's output and the next velocity profile.

    ``RolloutAdapter`` always yields the normalized next profile ``y`` and the
    physical current profile, so a tuned ``target`` can change per trial
    without reopening the data. ``"state"`` models predict the normalized
    next profile. ``"delta"`` models predict the normalized one-step change,
    using the normalizer's ``mean_delta``/``std_delta``, and the change is
    added back onto the current profile.
    """

    def __init__(self, normalizer: ZScoreNormalizer, mode: str = "state"):
        if mode not in ROLLOUT_TARGETS:
            raise ValueError(f"Rollout target must be one of {ROLLOUT_TARGETS}, got {mode!r}.")
        self.normalizer = normalizer
        self.transform = TargetTransformConfig(mode=mode)

    @property
    def mode(self) -> str:
        return self.transform.mode

    def encode(self, target: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """Return the training target for the normalized next profile ``target``."""
        if not self.transform.is_delta:
            return target
        following = self.normalizer.denormalize(target, "velocity")
        return self.normalizer.delta_normalize(following - current.to(following), "velocity")

    def decode(self, prediction: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """Return the physical next profile for a model output."""
        if not self.transform.is_delta:
            return self.normalizer.denormalize(prediction, "velocity")
        change = self.normalizer.delta_denormalize(prediction, "velocity")
        return current.to(change) + change


def rollout_target(config: Any, normalizer: ZScoreNormalizer) -> RolloutTarget:
    """Read a trial's ``target``; configs from before the option are ``"state"``."""
    mode = config.get("target", "state") if isinstance(config, Mapping) else "state"
    return RolloutTarget(normalizer, str(mode))


def fit_rollout_normalizer(data_dir: Path, max_cases: int | None = None) -> ZScoreNormalizer:
    """Fit branch and target normalization on the first ``max_cases`` training trajectories."""
    dataset = rollout_raw_dataset(data_dir, "train", full_trajectory=True, max_cases=max_cases)
    try:
        dataset_pde_name(dataset)
        return fit_zscore_normalizer(dataset, FIELD_NAMES, BRANCH_CONSTANT_NAMES)
    finally:
        dataset.close()


def open_rollout_split(data_dir: Path, split: str, normalizer: ZScoreNormalizer, n_radial: int,
                       *, max_cases: int | None = None, cache: bool = False):
    """Open the one-step pairs of a split's first ``max_cases`` trajectories (a context manager)."""
    return reader_split(
        lambda: rollout_raw_dataset(data_dir, split, preload=cache, max_cases=max_cases),
        lambda raw: RolloutAdapter(raw, normalizer, n_radial),
        cache=cache,
    )


def rollout_split_factory(args, normalizer: ZScoreNormalizer, n_radial: int):
    """Return the rollout runs' ``open_split(split, cache)``; ``run_operator`` resolves ``--data-cache``."""
    def factory(split, cache):
        return open_rollout_split(args.data_dir, split, normalizer, n_radial,
                                  max_cases=split_max_cases(args, split), cache=cache)

    return factory


@dataclass(frozen=True)
class RolloutTrajectories:
    """Full trajectories of one split that share a time-point count, stacked.

    ``positions`` are the trajectories' indices in the split; ``reference`` is
    the physical velocity, shaped (trajectories, times, radius).
    """

    positions: tuple[int, ...]
    case_ids: tuple[Any, ...]
    constants: torch.Tensor
    r: torch.Tensor
    times: torch.Tensor
    reference: torch.Tensor
    pde_names: tuple[str, ...] = ()


def load_rollout_trajectories(data_dir: Path, split: str, n_radial: int,
                              max_cases: int | None = None) -> tuple[RolloutTrajectories, ...]:
    """Read a split's first ``max_cases`` full trajectories once, grouped by time-point count."""
    groups: dict[int, list[tuple[Any, ...]]] = {}
    raw = rollout_raw_dataset(data_dir, split, full_trajectory=True, max_cases=max_cases)
    try:
        for position in range(len(raw)):
            sample = raw[position]
            r = sample["output_coordinates"]["r"]
            if r.numel() != n_radial:
                raise ValueError(
                    f"{split.capitalize()} trajectory radial resolution differs from training resolution."
                )
            times = torch.cat((sample["input_coordinates"]["t"], sample["output_coordinates"]["t"]))
            reference = torch.cat((sample["input_fields"]["velocity"], sample["output_fields"]["velocity"]))
            groups.setdefault(times.numel(), []).append((
                position, sample["metadata"]["case_index"], rollout_constants(sample), r, times, reference,
                str(sample["metadata"].get("physicsnemo_pde", "")),
            ))
    finally:
        raw.close()
    if not groups:
        raise RuntimeError(f"The {split} split has no trajectories to roll out.")
    return tuple(
        RolloutTrajectories(
            positions=tuple(item[0] for item in items),
            case_ids=tuple(item[1] for item in items),
            constants=torch.stack([item[2] for item in items]),
            r=torch.stack([item[3] for item in items]),
            times=torch.stack([item[4] for item in items]),
            reference=torch.stack([item[5] for item in items]),
            pde_names=tuple(item[6] for item in items),
        )
        for items in groups.values()
    )


def validation_trajectories(args, n_radial: int) -> tuple[RolloutTrajectories, ...]:
    """Load the validation trajectories that rollout trainers select epochs on."""
    return load_rollout_trajectories(args.data_dir, "valid", n_radial, split_max_cases(args, "valid"))


def recursive_rollout(model: nn.Module, target: RolloutTarget, normalizer: ZScoreNormalizer,
                      trajectories: RolloutTrajectories, device: torch.device,
                      dtype: torch.dtype, *, timer: ForwardTimer | None = None) -> torch.Tensor:
    """Roll every trajectory out from its first profile; return physical velocity on the CPU.

    All trajectories advance together, one forward call per time step, and
    ``target`` decodes each output into the next physical profile. The result
    has the shape of ``trajectories.reference``; its first profile is the given one.
    ``timer``, if given, accumulates the model calls.
    """
    constants = trajectories.constants.to(device=device, dtype=dtype)
    times = trajectories.times.to(device=device, dtype=dtype)
    x = trajectories.r.to(device=device, dtype=dtype) / constants[:, :1]
    current = trajectories.reference[:, 0].to(device=device, dtype=dtype)
    profiles = [current]
    for step in range(1, times.shape[1]):
        branch = rollout_branch(normalizer, current, constants, times[:, step - 1], times[:, step])
        output = model(branch, x) if timer is None else timer(model, branch, x)
        current = target.decode(output, current)
        profiles.append(current)
    return torch.stack(profiles, dim=1).to(device="cpu", dtype=trajectories.reference.dtype)


def rollout_scores(rollouts: Sequence[tuple[torch.Tensor, torch.Tensor]],
                   normalizer: ZScoreNormalizer) -> dict[str, float]:
    """Score recursive rollouts, one case per trajectory, excluding the given first profile.

    ``rollouts`` holds ``(prediction, reference)`` physical velocities shaped
    (trajectories, times, radius). Returns the :class:`StreamingMultiFieldMetrics`
    scores, among them the pooled physical ``relative_l2`` and the mean
    per-trajectory ``normalized_relative_l2`` (re-normalized with the state
    statistics, so state and delta models are scored alike).
    """
    metrics = StreamingMultiFieldMetrics(FIELD_NAMES, channel_axis=1)
    for prediction, reference in rollouts:
        predicted, expected = prediction[:, 1:].unsqueeze(1), reference[:, 1:].unsqueeze(1)
        metrics.update(
            predicted, expected,
            normalized_prediction=normalizer.normalize(predicted, "velocity"),
            normalized_target=normalizer.normalize(expected, "velocity"),
        )
    return metrics.compute()


def rollout_validation(trajectories: Sequence[RolloutTrajectories], normalizer: ZScoreNormalizer,
                       target: Callable[[], RolloutTarget]) -> ValidationHook:
    """Score each epoch on recursive full-horizon rollouts of the validation trajectories.

    Reports :data:`ROLLOUT_SELECTION_METRIC`, the test ``normalized_relative_l2``
    of :func:`rollout_scores` computed on these trajectories. ``target()``
    returns the current decoding (trainers read it from their live config). A
    rollout that turns non-finite, or a score above :data:`ROLLOUT_ERROR_CAP`,
    scores the cap.
    """
    trajectories = tuple(trajectories)

    def compute(model, device, dtype):
        decoding = target()
        rollouts = [(recursive_rollout(model, decoding, normalizer, group, device, dtype), group.reference)
                    for group in trajectories]
        score = ROLLOUT_ERROR_CAP
        if all(bool(torch.isfinite(prediction).all()) for prediction, _ in rollouts):
            score = rollout_scores(rollouts, normalizer)["normalized_relative_l2"]
        if not math.isfinite(score) or score > ROLLOUT_ERROR_CAP:
            score = ROLLOUT_ERROR_CAP
        return {ROLLOUT_SELECTION_METRIC: score}

    return ValidationHook((ROLLOUT_SELECTION_METRIC,), compute)


def evaluate_rollout_run(trainer, data, context, normalizer: ZScoreNormalizer,
                         data_dir: Path, n_radial: int, *, cases: int = 2,
                         max_cases: int | None = None) -> EvaluationOutcome:
    """Score teacher-forced windows and recursive trajectories in physical units.

    The trainer's ``target`` (see :class:`RolloutTarget`) decides how a model
    output becomes the next profile; trainers without one predict states. The
    recursive scores come from :func:`recursive_rollout` and
    :func:`rollout_scores`, the same code that selects epochs in validation.
    ``inference_seconds`` is the model-call time of the recursive rollouts only.
    Logs teacher-forced rollout residuals (``teacher_forced_physics_loss``,
    ``teacher_forced_constraint_loss``) separately from recursive-trajectory
    shared-stencil residuals (``recursive_shared_*``) and the analytical
    reference solution's discrete residual on the identical shared stencil
    (``reference_shared_*``).
    """
    model = trainer.model.to(context.device).eval()
    dtype = getattr(context, "dtype", torch.float32)
    target = rollout_target(trainer.config, normalizer)
    one_step = StreamingRegressionMetrics()
    timer = ForwardTimer(context.device)
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=int(trainer.config["batch_size"])):
            predicted = model(batch["branch"].to(context.device), batch["x"].to(context.device))
            predicted = target.decode(predicted.cpu(), batch["current"])
            reference = normalizer.denormalize(batch["y"], "velocity")
            one_step.update(predicted, reference)
        groups = load_rollout_trajectories(data_dir, "test", n_radial, max_cases)
        predictions = [recursive_rollout(model, target, normalizer, group, context.device, dtype, timer=timer)
                       for group in groups]
    collected_trajectories = (
        (prediction[row], group.reference[row], group.times[row], group.r[row],
         group.constants[row], group.pde_names[row])
        for prediction, group in zip(predictions, groups)
        for row in range(len(group.positions))
    )
    scores = {f"one_step_{key}": value for key, value in one_step.compute().items()}
    scores.update(rollout_scores([(prediction, group.reference)
                                  for prediction, group in zip(predictions, groups)], normalizer))
    arrays = {key: [] for key in ("case_ids", "reference", "prediction", "t", "r")}
    kept = sorted((position, index, row) for index, group in enumerate(groups)
                  for row, position in enumerate(group.positions))[:cases]
    for _, index, row in kept:
        group = groups[index]
        arrays["case_ids"].append(group.case_ids[row])
        arrays["reference"].append(group.reference[row].unsqueeze(0).numpy())
        arrays["prediction"].append(predictions[index][row].unsqueeze(0).numpy())
        arrays["t"].append(group.times[row].numpy())
        arrays["r"].append(group.r[row].numpy())
    diagnostics = trainer.evaluate_losses(data, context)
    scores.update({key: value for key, value in diagnostics.items() if key.endswith("_loss")})

    # Post-timer teacher-forced fallback strictly for trainers omitting physics/constraint losses
    need_tf_pde = "pde_loss" not in scores
    need_tf_bc = "boundary_loss" not in scores
    if need_tf_pde or need_tf_bc:
        tf_pde_sum = 0.0
        tf_bc_sum = 0.0
        tf_count = 0
        tf_informer: PhysicsInformer | None = None
        tf_pde_name: str | None = None
        tf_radial_spacing: float | None = None
        with torch.no_grad():
            for batch in DataLoader(data, batch_size=int(trainer.config["batch_size"])):
                if not (
                    "physicsnemo_pde" in batch
                    and "constants" in batch
                    and "t_now" in batch
                    and "t_next" in batch
                    and "current" in batch
                    and n_radial >= 3
                ):
                    break
                if tf_informer is None:
                    raw_names = batch["physicsnemo_pde"]
                    pde_cand = str(raw_names if isinstance(raw_names, str) else raw_names[0])
                    x0 = batch["x"][0]
                    dx0 = x0[1:] - x0[:-1]
                    if pde_cand in PDE_REGISTRY and torch.allclose(
                        dx0, dx0[0].expand_as(dx0), rtol=1.0e-4, atol=1.0e-6
                    ):
                        tf_pde_name = pde_cand
                        tf_radial_spacing = float(dx0[0])
                        tf_informer = make_physics_informer(
                            tf_pde_name, tf_radial_spacing, context.device
                        )
                if tf_informer is None or tf_pde_name is None or tf_radial_spacing is None:
                    break
                predicted = model(batch["branch"].to(context.device), batch["x"].to(context.device))
                moved_batch = {
                    k: v.to(device=context.device, dtype=predicted.dtype)
                    if isinstance(v, torch.Tensor)
                    else v
                    for k, v in batch.items()
                }
                tf_pde, tf_bc = rollout_physics_losses(
                    predicted,
                    moved_batch,
                    normalizer,
                    tf_informer,
                    pde_name=tf_pde_name,
                    radial_spacing=tf_radial_spacing,
                    target=target,
                )
                bs = int(predicted.shape[0])
                tf_pde_sum += float(tf_pde.detach().cpu()) * bs
                tf_bc_sum += float(tf_bc.detach().cpu()) * bs
                tf_count += bs
        if tf_count > 0:
            if need_tf_pde:
                scores["teacher_forced_physics_loss"] = tf_pde_sum / tf_count
            if need_tf_bc:
                scores["teacher_forced_constraint_loss"] = tf_bc_sum / tf_count
    if "pde_loss" in scores:
        scores["teacher_forced_physics_loss"] = float(scores["pde_loss"])
    if "boundary_loss" in scores:
        scores["teacher_forced_constraint_loss"] = float(scores["boundary_loss"])

    # Post-timer recursive-trajectory shared-stencil residuals and reference baselines
    recursive_sums: dict[str, float] = {}
    reference_sums: dict[str, float] = {}
    shared_case_count = 0
    shared_informer: PhysicsInformer | None = None
    shared_spacing: float | None = None
    with torch.no_grad():
        for prediction, reference, times, r, constants, pde_cand in collected_trajectories:
            if len(times) < 3 or n_radial < 3 or pde_cand not in PDE_REGISTRY:
                continue
            x_cpu = r / constants[0]
            dx = x_cpu[1:] - x_cpu[:-1]
            if not torch.allclose(dx, dx[0].expand_as(dx), rtol=1.0e-4, atol=1.0e-6):
                continue
            if shared_informer is None:
                shared_spacing = float(dx[0])
                shared_informer = make_physics_informer(
                    pde_cand, shared_spacing, context.device
                )
            assert shared_spacing is not None
            rec_res = transient_pipe_shared_residuals(
                prediction.unsqueeze(0).to(context.device),
                times.unsqueeze(0).to(context.device),
                r.unsqueeze(0).to(context.device),
                constants.unsqueeze(0).to(context.device),
                shared_informer,
                radial_spacing=shared_spacing,
            )
            ref_res = transient_pipe_shared_residuals(
                reference.unsqueeze(0).to(context.device),
                times.unsqueeze(0).to(context.device),
                r.unsqueeze(0).to(context.device),
                constants.unsqueeze(0).to(context.device),
                shared_informer,
                radial_spacing=shared_spacing,
            )
            for key, val in rec_res.items():
                rec_key = f"recursive_{key}"
                recursive_sums[rec_key] = recursive_sums.get(rec_key, 0.0) + float(val.detach().cpu())
            for key, val in ref_res.items():
                ref_key = f"reference_{key}"
                reference_sums[ref_key] = reference_sums.get(ref_key, 0.0) + float(val.detach().cpu())
            shared_case_count += 1
    if shared_case_count > 0:
        for key, total in recursive_sums.items():
            scores[key] = total / shared_case_count
        for key, total in reference_sums.items():
            scores[key] = total / shared_case_count
    return EvaluationOutcome(
        scores,
        {**{key: np.asarray(value) for key, value in arrays.items()},
         "labels": np.asarray(FIELD_NAMES), "coordinate_names": np.asarray(("t", "r"))},
        timer.seconds,
    )


class RolloutDeepXDEGrid(nn.Module):
    """Present a shared radial grid to a DeepXDE Cartesian network."""

    def __init__(self, network: nn.Module, n_radial: int):
        super().__init__()
        self.network = network
        self.n_radial = n_radial

    def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if branch.ndim != 2 or x.ndim != 2 or branch.shape[0] != x.shape[0]:
            raise ValueError("Expected branch [batch, features] and x [batch, radius].")
        if x.shape[1] != self.n_radial:
            raise ValueError("Rollout radial grid differs from the model resolution.")
        if not torch.allclose(x, x[0:1].expand_as(x), rtol=1e-5, atol=1e-7):
            raise ValueError("DeepXDE Cartesian batches require a shared radial grid.")
        trunk = (2.0 * x[0] - 1.0).unsqueeze(-1)
        return self.network((branch, trunk))


def rollout_batch(batch: Mapping[str, Any], device: torch.device, dtype: torch.dtype):
    branch = batch["branch"].to(device=device, dtype=dtype)
    x = batch["x"].to(device=device, dtype=dtype)
    target = batch["y"].to(device=device, dtype=dtype)
    return (branch, x), target, batch


def rollout_architecture(config: Mapping[str, Any]) -> DeepONetTrainingConfig:
    """Build the architecture options used by both DeepXDE rollout models."""
    return DeepONetTrainingConfig(
        width=int(config["width"]),
        latent_width=int(config["latent_width"]),
        branch_hidden_layers=int(config["branch_hidden_layers"]),
        trunk_hidden_layers=int(config["trunk_hidden_layers"]),
        activation=str(config["activation"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )


class RolloutTrainerBase(OperatorTrainer):
    """Shared rollout losses, metrics, and checkpoint metadata for any
    ``model(branch, x)`` one-step network that predicts the normalized next profile.

    Training minimizes the one-step MSE. With ``validation`` trajectories, the
    kept epoch is the one with the lowest :data:`ROLLOUT_SELECTION_METRIC`
    (see :func:`rollout_validation`). Without them (reloading a checkpoint for
    evaluation), the one-step ``relative_l2`` is the checkpoint metric.
    """

    def __init__(self, config: Mapping[str, Any], normalizer: ZScoreNormalizer,
                 n_radial: int, *, model_id: str,
                 model_builder: Callable[[Mapping[str, Any], int], nn.Module],
                 pod_metadata: Mapping[str, Any] | None = None,
                 validation: Sequence[RolloutTrajectories] | None = None):
        self.n_radial = n_radial
        self.model_id = model_id
        self.normalizer = normalizer
        self.model_builder = model_builder
        super().__init__(
            lambda cfg: self.model_builder(cfg, self.n_radial),
            config,
            batch_adapter=rollout_batch,
            loss_terms=[LossTerm("one_step_mse_loss", lambda prediction, target, batch: F.mse_loss(prediction, target))],
            checkpoint_metric="relative_l2" if validation is None else ROLLOUT_SELECTION_METRIC,
            validation_hook=None if validation is None else rollout_validation(
                validation, normalizer, lambda: RolloutTarget(normalizer)),
            metric_adapter=lambda prediction, target, batch: (
                self.normalizer.denormalize(prediction, "velocity"),
                self.normalizer.denormalize(target, "velocity"),
            ),
            checkpoint_metadata={
                "normalizer": normalizer.state_dict(),
                "n_radial": n_radial,
                "model_id": model_id,
                "constant_names": list(BRANCH_CONSTANT_NAMES),
                "branch_time_features": ["fourier_time", "fourier_step"],
                "pod": pod_metadata,
            },
        )

    def _restore_model_metadata(self, metadata: Mapping[str, Any]) -> None:
        """Allow model-specific trainers to restore state before model creation."""

    def _model_from_payload(self, payload, *, device, dtype):
        metadata = payload["metadata"]
        if metadata["model_id"] != self.model_id:
            raise ValueError("Checkpoint model ID does not match this trainer.")
        self.n_radial = int(metadata["n_radial"])
        self.normalizer = normalizer_from_state_dict(metadata["normalizer"])
        self._restore_model_metadata(metadata)
        return super()._model_from_payload(payload, device=device, dtype=dtype)


def rollout_search_space() -> dict[str, Any]:
    """Hyperparameters shared by direct and POD DeepONet rollouts."""
    return {
        "width": tune.choice([64, 128]),
        "branch_hidden_layers": tune.choice([2, 3]),
        "activation": tune.choice(["gelu", "tanh"]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([4, 8, 16]),
    }


def prepare_rollout_run(args):
    """Fit training-only preprocessing; return the normalizer and the radial node count."""
    train_cases = split_max_cases(args, "train")
    normalizer = fit_rollout_normalizer(args.data_dir, train_cases)
    raw = rollout_raw_dataset(args.data_dir, "train", max_cases=train_cases)
    try:
        n_radial = int(raw[0]["input_fields"]["velocity"].shape[-1])
    finally:
        raw.close()
    return normalizer, n_radial


def run_rollout_experiment(args, normalizer: ZScoreNormalizer, n_radial: int,
                           model_id: str, trainer_factory, search_space, *,
                           prep_timings: Mapping[str, float] | None = None) -> None:
    """Run the common tuning, training, and rollout evaluation workflow."""
    run_operator(args, PROBLEM, OperatorExperiment(
        model_id=model_id,
        open_split=rollout_split_factory(args, normalizer, n_radial),
        make_trainer=trainer_factory,
        search_space=search_space,
        evaluate=lambda trainer, data, context: evaluate_rollout_run(
            trainer, data, context, normalizer, args.data_dir, n_radial,
            cases=args.plot_cases, max_cases=args.max_cases,
        ),
        tune_metric=ROLLOUT_TUNE_METRIC,
        protocol=ROLLOUT_PROTOCOL,
    ), prep_timings=prep_timings)


# ---------------------------------------------------------------------------
# PhysicsNeMo data/physics variants shared by the ``*_physics_*`` scripts.

PHYSICS_WEIGHT_KEYS = ("pde_weight", "boundary_weight")


def make_physics_informer(pde_name: str, radial_spacing: float,
                          device: torch.device) -> PhysicsInformer:
    """Construct a metadata-selected cylindrical momentum evaluator."""
    try:
        equation = PDE_REGISTRY[pde_name]()
    except KeyError as exc:
        raise ValueError(f"Unsupported PhysicsNeMo PDE {pde_name!r}.") from exc
    return PhysicsInformer(
        required_outputs=["momentum"],
        equations=equation,
        grad_method="meshless_finite_difference",
        fd_dx=radial_spacing,
        device=str(device),
    )


def _validate_batch_pde(batch: Mapping[str, Any], expected: str) -> None:
    names = batch["physicsnemo_pde"]
    if isinstance(names, str):
        names = [names]
    observed = {str(name) for name in names}
    if observed != {expected}:
        raise ValueError(
            f"Batch PDE metadata {sorted(observed)} does not match {expected!r}."
        )


def transient_pipe_shared_residuals(
    velocity_physical: torch.Tensor,
    times: torch.Tensor,
    radial: torch.Tensor,
    constants: torch.Tensor,
    informer: PhysicsInformer,
    *,
    radial_spacing: float,
) -> dict[str, torch.Tensor]:
    """Compute centered-time, meshless-radial PDE and BC/IC MSEs on complete trajectories.

    This canonical stencil is shared across one-pass field models, recursive
    rollout trajectories, and analytical reference trajectories so residual
    metrics are directly comparable across architectures and training regimes.
    """
    if velocity_physical.ndim != 3:
        raise ValueError(
            "Expected physical velocity with shape (batch, time, radius); "
            f"received {tuple(velocity_physical.shape)}."
        )
    if velocity_physical.shape[-2] < 3 or velocity_physical.shape[-1] < 3:
        raise ValueError("Shared transient residual requires at least three points per axis.")

    constants = constants.to(device=velocity_physical.device, dtype=velocity_physical.dtype)
    radius, length, viscosity, pressure_drop, density = constants.unbind(dim=1)
    steady_max_velocity = pressure_drop * radius.square() / (
        4.0 * viscosity * length
    )
    dimensionless_velocity = velocity_physical / steady_max_velocity[:, None, None]

    time_values = times.to(device=velocity_physical.device, dtype=velocity_physical.dtype)
    radial_values = radial.to(device=velocity_physical.device, dtype=velocity_physical.dtype)
    kinematic_viscosity = viscosity / density
    tau = kinematic_viscosity[:, None] * time_values / radius[:, None].square()
    x = radial_values / radius[:, None]

    radial_differences = x[:, 1:] - x[:, :-1]
    expected_dx = torch.as_tensor(
        radial_spacing,
        device=velocity_physical.device,
        dtype=velocity_physical.dtype,
    )
    if not torch.allclose(
        radial_differences,
        expected_dx.expand_as(radial_differences),
        rtol=1.0e-4,
        atol=1.0e-6,
    ):
        raise ValueError("Batch does not match the PhysicsInformer radial spacing.")
    tau_step = tau[:, 2:] - tau[:, :-2]
    if torch.any(tau_step <= 0.0):
        raise ValueError("Dimensionless time coordinates must be increasing.")

    velocity_t = (
        dimensionless_velocity[:, 2:, 1:-1]
        - dimensionless_velocity[:, :-2, 1:-1]
    ) / tau_step[:, :, None]
    center = dimensionless_velocity[:, 1:-1, 1:-1]
    radial_coordinate = x[:, None, 1:-1].expand_as(center)
    residual = informer.forward(
        {
            "velocity": center,
            "velocity>>x::1": dimensionless_velocity[:, 1:-1, 2:],
            "velocity>>x::-1": dimensionless_velocity[:, 1:-1, :-2],
            "velocity__t": velocity_t,
            "x": radial_coordinate,
        }
    )["momentum"]
    pde_loss = residual.square().mean()

    initial_loss = dimensionless_velocity[:, 0, :].square().mean()
    wall_loss = dimensionless_velocity[:, :, -1].square().mean()
    center_gradient = (
        -3.0 * dimensionless_velocity[:, :, 0]
        + 4.0 * dimensionless_velocity[:, :, 1]
        - dimensionless_velocity[:, :, 2]
    ) / (2.0 * expected_dx)
    center_loss = center_gradient.square().mean()
    constraint_loss = (initial_loss + wall_loss + center_loss) / 3.0
    return {
        "shared_pde_residual_mse": pde_loss,
        "shared_ic_residual_mse": initial_loss,
        "shared_wall_residual_mse": wall_loss,
        "shared_centerline_residual_mse": center_loss,
        "shared_bc_residual_mse": constraint_loss,
    }


def evaluate_transient_pipe_reference_residuals(
    data_dir: Path,
    split: str = "test",
    *,
    max_cases: int | None = None,
    device: torch.device = torch.device("cpu"),
) -> dict[str, float]:
    """Compute the analytical reference discrete residual baseline on a split."""
    raw = rollout_raw_dataset(data_dir, split, full_trajectory=True, max_cases=max_cases)
    try:
        if len(raw) == 0:
            return {}
        pde_name = dataset_pde_name(raw)
        first = raw[0]
        r0 = first["output_coordinates"]["r"]
        c0 = rollout_constants(first)
        x0 = r0 / c0[0]
        dx = x0[1:] - x0[:-1]
        if r0.numel() < 3 or not torch.allclose(dx, dx[0].expand_as(dx), rtol=1.0e-4, atol=1.0e-6):
            raise ValueError("Reference residual evaluation requires a uniform radial grid with >= 3 nodes.")
        radial_spacing = float(dx[0])
        informer = make_physics_informer(pde_name, radial_spacing, device)
        totals: dict[str, float] = {}
        count = 0
        with torch.no_grad():
            for index in range(len(raw)):
                sample = raw[index]
                constants = rollout_constants(sample)
                r = sample["output_coordinates"]["r"]
                times = torch.cat((sample["input_coordinates"]["t"], sample["output_coordinates"]["t"]))
                reference = torch.cat((sample["input_fields"]["velocity"], sample["output_fields"]["velocity"]))
                res = transient_pipe_shared_residuals(
                    reference.unsqueeze(0).to(device),
                    times.unsqueeze(0).to(device),
                    r.unsqueeze(0).to(device),
                    constants.unsqueeze(0).to(device),
                    informer,
                    radial_spacing=radial_spacing,
                )
                for key, val in res.items():
                    ref_key = f"reference_{key}"
                    totals[ref_key] = totals.get(ref_key, 0.0) + float(val.detach().cpu())
                count += 1
        return {key: total / count for key, total in totals.items()}
    finally:
        raw.close()


def field_physics_losses(  # pylint: disable=too-many-arguments,too-many-locals
    prediction_normalized: torch.Tensor,
    batch: Mapping[str, Any],
    normalizer: ZScoreNormalizer,
    informer: PhysicsInformer,
    *,
    pde_name: str,
    radial_spacing: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return nondimensional PDE-residual and condition losses for whole fields.

    ``TransientHagenPoiseuille`` uses ``x=r/R`` and
    ``tau=nu*t/R**2``. PhysicsInformer computes the radial derivatives from
    meshless centered stencils; the centered time derivative is supplied as
    ``velocity__t`` because the PDE intentionally declares time as an external
    derivative.
    """
    _validate_batch_pde(batch, pde_name)
    if prediction_normalized.ndim != 4 or prediction_normalized.shape[1] != 1:
        raise ValueError(
            "Expected normalized velocity with shape (batch, 1, time, radius); "
            f"received {tuple(prediction_normalized.shape)}."
        )
    velocity = normalizer.denormalize(
        prediction_normalized[:, 0], "velocity"
    )
    shared = transient_pipe_shared_residuals(
        velocity,
        batch["t"],
        batch["r"],
        batch["physics_constants"],
        informer,
        radial_spacing=radial_spacing,
    )
    return shared["shared_pde_residual_mse"], shared["shared_bc_residual_mse"]


def rollout_physics_losses(prediction: torch.Tensor, batch: Mapping[str, Any],
                           normalizer, informer: PhysicsInformer, *, pde_name: str,
                           radial_spacing: float,
                           target: RolloutTarget | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the backward-time momentum ``pde_loss`` and the next profile's ``boundary_loss``.

    ``target`` turns the model output into the next profile (default: the
    output is the normalized next profile).
    """
    names = batch["physicsnemo_pde"]
    if isinstance(names, str):
        names = [names]
    if set(names) != {pde_name}:
        raise ValueError("Batch PDE metadata does not match the configured equation.")
    if prediction.ndim != 2 or prediction.shape[-1] < 3:
        raise ValueError("Physics loss requires [batch, radius] with at least three nodes.")
    constants = batch["constants"].to(device=prediction.device, dtype=prediction.dtype)
    radius, length, viscosity, pressure_drop, _density = constants.unbind(dim=-1)
    velocity_scale = pressure_drop * radius.square() / (4.0 * viscosity * length)
    current = batch["current"].to(device=prediction.device, dtype=prediction.dtype)
    target = target or RolloutTarget(normalizer)
    following = target.decode(prediction, current) / velocity_scale[:, None]
    current = current / velocity_scale[:, None]
    _, dtau = fourier_times(batch["t_now"], batch["t_next"], constants)
    if torch.any(dtau <= 0):
        raise ValueError("Dimensionless time step must be positive.")
    x = batch["x"].to(device=prediction.device, dtype=prediction.dtype)
    dx = x[:, 1:] - x[:, :-1]
    if not torch.allclose(dx, torch.full_like(dx, radial_spacing), rtol=1e-4, atol=1e-6):
        raise ValueError("Batch radial spacing differs from the PhysicsInformer spacing.")
    center = following[:, 1:-1]
    residual = informer.forward({
        "velocity": center,
        "velocity>>x::1": following[:, 2:],
        "velocity>>x::-1": following[:, :-2],
        "velocity__t": (following[:, 1:-1] - current[:, 1:-1]) / dtau[:, None],
        "x": x[:, 1:-1],
    })["momentum"]
    wall_loss = following[:, -1].square().mean()
    center_gradient = (-3.0 * following[:, 0] + 4.0 * following[:, 1] - following[:, 2]) / (2.0 * radial_spacing)
    return residual.square().mean(), (wall_loss + center_gradient.square().mean()) / 2.0


def physics_search_space(space: dict[str, Any], variant: str) -> dict[str, Any]:
    """Add the physics loss weights: fixed at 0 for ``data``, tuned for ``physics``."""
    # Self-contained: paper/export_model_tables.py compiles this helper on its own.
    if variant == "data":
        space.update({key: 0.0 for key in PHYSICS_WEIGHT_KEYS})
    elif variant == "physics":
        space.update({key: tune.loguniform(1e-4, 1e-1) for key in PHYSICS_WEIGHT_KEYS})
    else:
        raise ValueError(f"Unknown variant {variant!r}.")
    return space


def physics_trainer(build_model: Callable[[Mapping[str, Any]], nn.Module],
                    config: Mapping[str, Any], normalizer, *, losses, informer: PhysicsInformer,
                    pde_name: str, radial_spacing: float, variant: str,
                    checkpoint_metadata: Mapping[str, Any], batch_adapter=None,
                    metric_adapter=None, checkpoint_metric: str = "relative_l2",
                    data_term: str = "normalized_mse_loss",
                    validation_hook: ValidationHook | None = None) -> OperatorTrainer:
    """Build the data/physics trainer shared by the PhysicsNeMo scripts.

    ``data_term`` names the MSE between the model output and its target.
    ``losses(prediction, batch, normalizer, informer, pde_name=, radial_spacing=)``
    returns ``pde_loss`` and ``boundary_loss``. The ``data`` variant zeroes both
    weights and skips the residuals while training; validation still reports them.
    ``metric_adapter(prediction, target, batch)`` defaults to denormalizing both
    as velocity states. ``checkpoint_metric="normalized_relative_l2"`` adds that
    per-case term at weight 0 so the trainer can select on it. ``validation_hook``
    adds its metrics to every epoch's validation (see :class:`ValidationHook`).
    """
    config = dict(config)
    if variant == "data":
        config.update({key: 0.0 for key in PHYSICS_WEIGHT_KEYS})
    elif variant != "physics":
        raise ValueError(f"Unknown variant {variant!r}.")
    active = any(float(config.get(key, 0.0)) > 0.0 for key in PHYSICS_WEIGHT_KEYS)

    def forward(model, inputs, batch, *, compute_physics=True):
        prediction = model(*inputs) if isinstance(inputs, tuple) else model(inputs)
        if compute_physics and (active or not model.training):
            batch["pde_loss"], batch["boundary_loss"] = losses(
                prediction, batch, normalizer, informer,
                pde_name=pde_name, radial_spacing=radial_spacing,
            )
        else:
            zero = prediction.new_zeros(())
            batch["pde_loss"], batch["boundary_loss"] = zero, zero
        return prediction

    options = {} if batch_adapter is None else {"batch_adapter": batch_adapter}
    terms = [LossTerm(data_term, lambda p, t, b: F.mse_loss(p, t))]
    if checkpoint_metric == "normalized_relative_l2":
        terms.append(LossTerm("normalized_relative_l2",
                              lambda p, t, b: relative_l2_loss(p, t, eps=1.0e-8), weight=0.0))
    terms += [
        LossTerm("pde_loss", lambda p, t, b: b["pde_loss"], float(config["pde_weight"]), physics=True),
        LossTerm("boundary_loss", lambda p, t, b: b["boundary_loss"], float(config["boundary_weight"]), physics=True),
    ]
    return OperatorTrainer(
        build_model, config,
        forward_adapter=forward,
        loss_terms=terms,
        metric_adapter=metric_adapter or (
            lambda p, t, b: (normalizer.denormalize(p, "velocity"), normalizer.denormalize(t, "velocity"))
        ),
        checkpoint_metric=checkpoint_metric,
        checkpoint_metadata=checkpoint_metadata,
        validation_hook=validation_hook,
        **options,
    )


def rollout_physics_trainer(build_model: Callable[[Mapping[str, Any]], nn.Module],
                            config: Mapping[str, Any], normalizer: ZScoreNormalizer, *,
                            informer: PhysicsInformer, pde_name: str, radial_spacing: float,
                            variant: str, checkpoint_metadata: Mapping[str, Any],
                            validation: Sequence[RolloutTrajectories] | None = None) -> OperatorTrainer:
    """Build a rollout physics trainer for the config's ``target`` (``"state"`` or ``"delta"``).

    ``one_step_mse_loss`` compares the model output with the encoded target (the
    normalized next profile, or the normalized one-step change). The physics
    losses and the one-step metrics use the decoded next profile. With
    ``validation`` trajectories, the kept epoch is the one with the lowest
    :data:`ROLLOUT_SELECTION_METRIC`, which rolls them out recursively and
    decodes every step, so state and delta trials are compared on the same
    scale; without them (reloading a checkpoint), it is the one-step
    ``relative_l2``. The target is read from the trainer's config, which a
    reloaded checkpoint restores.
    """
    trainer: OperatorTrainer | None = None

    def target() -> RolloutTarget:
        return rollout_target(trainer.config if trainer is not None else config, normalizer)

    def batch_adapter(raw_batch, device, dtype):
        inputs, following, batch = rollout_physics_batch(raw_batch, device, dtype)
        return inputs, target().encode(following, batch["current"]), batch

    def losses(prediction, batch, normalizer, informer, **options):
        return rollout_physics_losses(prediction, batch, normalizer, informer, target=target(), **options)

    def metric_adapter(prediction, _target, batch):
        current = batch["current"].to(prediction)
        return (target().decode(prediction, current),
                normalizer.denormalize(batch["y"].to(prediction), "velocity"))

    trainer = physics_trainer(
        build_model, config, normalizer, losses=losses, informer=informer,
        pde_name=pde_name, radial_spacing=radial_spacing, variant=variant,
        checkpoint_metadata=checkpoint_metadata, batch_adapter=batch_adapter,
        metric_adapter=metric_adapter, data_term="one_step_mse_loss",
        checkpoint_metric="relative_l2" if validation is None else ROLLOUT_SELECTION_METRIC,
        validation_hook=None if validation is None else rollout_validation(validation, normalizer, target),
    )
    return trainer


def _unwrap_normalizer(data: Any, trainer: Any) -> ZScoreNormalizer | None:
    cursor = data
    visited: set[int] = set()
    while cursor is not None and id(cursor) not in visited:
        visited.add(id(cursor))
        norm = getattr(cursor, "normalizer", None)
        if isinstance(norm, ZScoreNormalizer):
            return norm
        cursor = getattr(cursor, "dataset", None)
    meta = getattr(trainer, "checkpoint_metadata", None) or {}
    if "normalizer" in meta:
        return normalizer_from_state_dict(meta["normalizer"])
    return None


def physics_metrics(trainer, data, context):
    """Report field physics/constraint losses plus shared-stencil model and reference residuals."""
    losses = trainer.evaluate_losses(data, context)
    metrics: dict[str, float] = {
        name: float(losses[name])
        for name in ("pde_loss", "boundary_loss")
        if name in losses
    }
    normalizer = _unwrap_normalizer(data, trainer)
    if normalizer is None or len(data) == 0:
        return metrics
    model = trainer.model.to(context.device).eval()
    batch_size = int(trainer.config["batch_size"])
    model_sums: dict[str, float] = {}
    ref_sums: dict[str, float] = {}
    total_cases = 0
    informer: PhysicsInformer | None = None
    radial_spacing: float | None = None
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=batch_size):
            if "physics_constants" not in batch or "t" not in batch or "r" not in batch:
                return metrics
            if informer is None:
                raw_pde = batch.get("physicsnemo_pde", TransientHagenPoiseuille.__name__)
                pde_name = str(raw_pde if isinstance(raw_pde, str) else raw_pde[0])
                r0 = batch["r"][0]
                rad0 = batch["physics_constants"][0, 0]
                x0 = r0 / rad0
                dx0 = x0[1:] - x0[:-1]
                if pde_name not in PDE_REGISTRY or r0.numel() < 3 or not torch.allclose(
                    dx0, dx0[0].expand_as(dx0), rtol=1.0e-4, atol=1.0e-6
                ):
                    return metrics
                radial_spacing = float(dx0[0])
                informer = make_physics_informer(pde_name, radial_spacing, context.device)
            assert radial_spacing is not None
            x_in = batch["x"].to(device=context.device, dtype=context.dtype)
            pred_norm = model(x_in)
            pred_phys = normalizer.denormalize(pred_norm[:, 0], "velocity")
            ref_phys = normalizer.denormalize(
                batch["y"].to(device=context.device, dtype=pred_norm.dtype)[:, 0],
                "velocity",
            )
            n = int(pred_phys.shape[0])
            m_res = transient_pipe_shared_residuals(
                pred_phys,
                batch["t"].to(context.device),
                batch["r"].to(context.device),
                batch["physics_constants"].to(context.device),
                informer,
                radial_spacing=radial_spacing,
            )
            r_res = transient_pipe_shared_residuals(
                ref_phys,
                batch["t"].to(context.device),
                batch["r"].to(context.device),
                batch["physics_constants"].to(context.device),
                informer,
                radial_spacing=radial_spacing,
            )
            for key, val in m_res.items():
                model_sums[key] = model_sums.get(key, 0.0) + float(val.detach().cpu()) * n
            for key, val in r_res.items():
                ref_key = f"reference_{key}"
                ref_sums[ref_key] = ref_sums.get(ref_key, 0.0) + float(val.detach().cpu()) * n
            total_cases += n
    if total_cases > 0:
        for key, total in model_sums.items():
            metrics[key] = total / total_cases
        for key, total in ref_sums.items():
            metrics[key] = total / total_cases
    return metrics


def rollout_physics_batch(batch, device, dtype):
    """Move every tensor of a rollout batch; the physics losses need the metadata too."""
    moved = {key: value.to(device=device, dtype=dtype) if isinstance(value, torch.Tensor) else value
             for key, value in batch.items()}
    return (moved["branch"], moved["x"]), moved["y"], moved


def rollout_grid(args) -> tuple[str, int, float]:
    """Return the training PDE, radial node count and uniform r/R spacing."""
    # One sample per case: the PDE name and first profile match the rollout
    # windows without reading every one-step pair.
    raw = rollout_raw_dataset(args.data_dir, "train", full_trajectory=True,
                              max_cases=split_max_cases(args, "train"))
    try:
        pde_name = dataset_pde_name(raw)
        first = raw[0]
        n_radial = first["input_fields"]["velocity"].shape[-1]
        x = first["input_coordinates"]["r"] / first["constant_inputs"]["radius"]
        if n_radial < 3 or not torch.allclose(x[1:] - x[:-1], (x[1] - x[0]).expand_as(x[1:]), rtol=1e-5, atol=1e-7):
            raise ValueError("PhysicsNeMo rollout requires at least three uniformly spaced radial nodes.")
        return pde_name, n_radial, float(x[1] - x[0])
    finally:
        raw.close()


# ---------------------------------------------------------------------------
# Network wrappers: rollout models map ``(branch, x)`` to the next profile,
# field models map the broadcast constants ``x`` to the whole velocity field.

POD_VARIANCE_THRESHOLD = 0.999
# Current profile, branch constants, Fourier time and step, and r/R.
ROLLOUT_FNO_CHANNELS = 1 + len(BRANCH_CONSTANT_NAMES) + 2 + 1
ROLLOUT_BRANCH_FEATURES = len(BRANCH_CONSTANT_NAMES) + 2


def _check_rollout_inputs(branch: torch.Tensor, x: torch.Tensor, n_radial: int) -> None:
    if branch.ndim != 2 or x.ndim != 2 or branch.shape[0] != x.shape[0]:
        raise ValueError("Expected branch [batch, features] and x [batch, radius].")
    if x.shape[1] != n_radial or branch.shape[1] != n_radial + ROLLOUT_BRANCH_FEATURES:
        raise ValueError("Rollout inputs differ from the model resolution.")


def rollout_fno_channels(branch: torch.Tensor, x: torch.Tensor, n_radial: int) -> torch.Tensor:
    """Spread the rollout branch features over the radial grid as FNO channels.

    The scalars are broadcast across the grid and ``r/R`` is mapped to [-1, 1]
    as a coordinate channel. Returns ``[batch, ROLLOUT_FNO_CHANNELS, radius]``.
    """
    _check_rollout_inputs(branch, x, n_radial)
    profile = branch[:, :n_radial].unsqueeze(1)
    scalars = branch[:, n_radial:].unsqueeze(-1).expand(-1, -1, n_radial)
    coordinate = (2.0 * x - 1.0).unsqueeze(1)
    return torch.cat((profile, scalars, coordinate), dim=1)


class RolloutDeepONet(nn.Module):
    """PhysicsNeMo DeepONet for one rollout step; the trunk sees r/R in [-1, 1]."""

    def __init__(self, config: Mapping[str, Any], n_radial: int):
        super().__init__()
        self.n_radial = n_radial
        self.deeponet = PhysicsNeMoDeepONet(
            n_radial + ROLLOUT_BRANCH_FEATURES, 1,
            latent_width=int(config["latent_width"]),
            branch_width=int(config["branch_width"]),
            trunk_width=int(config["trunk_width"]),
            num_layers=int(config["depth"]),
            activation=str(config["activation"]),
        )

    def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        _check_rollout_inputs(branch, x, self.n_radial)
        return self.deeponet(branch, (2.0 * x - 1.0).unsqueeze(-1)).squeeze(1)


class RolloutPODDeepONet(nn.Module):
    """PhysicsNeMo POD-DeepONet for one rollout step on a fixed radial grid."""

    def __init__(self, config: Mapping[str, Any], n_radial: int, pod: PODTransform):
        super().__init__()
        if pod.output_shape != (n_radial,):
            raise ValueError("POD basis must represent one radial profile.")
        self.n_radial = n_radial
        self.deeponet = PhysicsNeMoPODDeepONet(
            n_radial + ROLLOUT_BRANCH_FEATURES, pod,
            branch_width=int(config["branch_width"]),
            num_layers=int(config["depth"]),
            activation=str(config["activation"]),
        )

    def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        _check_rollout_inputs(branch, x, self.n_radial)
        return self.deeponet(branch)


def field_trunk_grid(shape: tuple[int, int]) -> torch.Tensor:
    """Return the ``(t/t_end, r/R)`` grid mapped to [-1, 1]², flattened to ``[nt*nr, 2]``.

    Every generated case uses the same Fourier-number and r/R grids, so this is
    the grid the field FNO's positional embedding describes.
    """
    n_time, n_radial = shape
    time = torch.linspace(-1.0, 1.0, n_time)
    radius = torch.linspace(-1.0, 1.0, n_radial)
    return torch.stack(torch.meshgrid(time, radius, indexing="ij"), dim=-1).reshape(-1, 2)


def _field_branch(x: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Read the normalized constants that ``PhysicsFNOAdapter`` broadcasts over the grid."""
    if x.ndim != 4 or x.shape[1] != len(MODEL_CONSTANT_NAMES) or tuple(x.shape[-2:]) != shape:
        raise ValueError(
            f"Expected inputs [batch, {len(MODEL_CONSTANT_NAMES)}, {shape[0]}, {shape[1]}]; "
            f"got {tuple(x.shape)}."
        )
    return x[:, :, 0, 0]


class FieldDeepONet(nn.Module):
    """PhysicsNeMo DeepONet over the whole (t, r) field of one case."""

    def __init__(self, config: Mapping[str, Any], shape: tuple[int, int]):
        super().__init__()
        self.shape = tuple(int(size) for size in shape)
        self.deeponet = PhysicsNeMoDeepONet(
            len(MODEL_CONSTANT_NAMES), 2,
            latent_width=int(config["latent_width"]),
            branch_width=int(config["branch_width"]),
            trunk_width=int(config["trunk_width"]),
            num_layers=int(config["depth"]),
            activation=str(config["activation"]),
        )
        self.register_buffer("grid", field_trunk_grid(self.shape), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[batch, constants, nt, nr]`` inputs to ``[batch, 1, nt, nr]`` velocity."""
        prediction = self.deeponet(_field_branch(x, self.shape), self.grid.to(x.dtype))
        return prediction.reshape(x.shape[0], 1, *self.shape)


class FieldPODDeepONet(nn.Module):
    """PhysicsNeMo POD-DeepONet over the whole (t, r) field of one case."""

    def __init__(self, config: Mapping[str, Any], pod: PODTransform):
        super().__init__()
        if len(pod.output_shape) != 3 or pod.output_shape[0] != 1:
            raise ValueError(f"POD basis must represent [1, nt, nr] fields; got {pod.output_shape}.")
        self.shape = tuple(pod.output_shape[1:])
        self.deeponet = PhysicsNeMoPODDeepONet(
            len(MODEL_CONSTANT_NAMES), pod,
            branch_width=int(config["branch_width"]),
            num_layers=int(config["depth"]),
            activation=str(config["activation"]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[batch, constants, nt, nr]`` inputs to ``[batch, 1, nt, nr]`` velocity."""
        return self.deeponet(_field_branch(x, self.shape))


class _EncodedRolloutTargets(Dataset):
    """Expose a rollout adapter's targets encoded for one :class:`RolloutTarget`."""

    def __init__(self, adapter: RolloutAdapter, target: RolloutTarget):
        self.adapter = adapter
        self.target = target

    def __len__(self) -> int:
        return len(self.adapter)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.adapter[index]
        return {"target": self.target.encode(item["target"], item["current"])}


def fit_rollout_pod(data_dir: Path, normalizer, n_radial: int,
                    max_cases: int | None = None, *, preload: bool = False,
                    target: str = "state") -> PODTransform:
    """Fit the POD basis on every one-step pair of the first ``max_cases`` training trajectories.

    ``target`` picks what the basis spans: normalized next profiles
    (``"state"``) or normalized one-step changes (``"delta"``).
    """
    raw = rollout_raw_dataset(data_dir, "train", preload=preload, max_cases=max_cases)
    try:
        return fit_incremental_pod_dataset(
            _EncodedRolloutTargets(RolloutAdapter(raw, normalizer, n_radial),
                                   RolloutTarget(normalizer, target)),
            variance_threshold=POD_VARIANCE_THRESHOLD,
        )
    finally:
        raw.close()


class _FieldTargets(Dataset):
    """Expose normalized velocity fields as POD fitting targets."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"target": self.dataset[index]["y"]}


def fit_field_pod(data_dir: Path, normalizer: ZScoreNormalizer,
                  max_cases: int | None = None) -> PODTransform:
    """Fit the POD basis on the normalized fields of the first ``max_cases`` training cases."""
    with open_field_split(data_dir, "train", normalizer, max_cases=max_cases) as data:
        return fit_incremental_pod_dataset(
            _FieldTargets(data), variance_threshold=POD_VARIANCE_THRESHOLD
        )
