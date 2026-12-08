"""Shared problem specification and data preparation."""

from __future__ import annotations
import time
from pathlib import Path
from typing import Any, Callable, Mapping
import numpy as np
from physicsnemo.sym.eq.pde import PDE
from physicsnemo.sym.eq.phy_informer import PhysicsInformer
import torch
from ray import tune
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from chem_operator.models import DeepONetTrainingConfig
from chem_operator.datasets import ChemOperatorDataset, TargetTransformConfig
from experiments.paths import problem_paths
from chem_operator.models import FNOAdapter, FNOChannel, fit_fno_zscore_normalizer, fit_zscore_normalizer
from chem_operator.models import PhysicsNeMoDeepONet, PhysicsNeMoPODDeepONet, PODTransform, fit_incremental_pod_dataset
from chem_operator.normalization import ZScoreNormalizer, normalizer_from_state_dict
from experiments.pipe_flow_transient.dataset_generator import TransientHagenPoiseuille
from chem_operator.experiments import (
    DEFAULT_EVALUATION_BATCH_SIZE,
    EvaluationOutcome,
    LossTerm,
    OperatorExperiment,
    OperatorProblem,
    OperatorTrainer,
    StreamingRegressionMetrics,
    split_max_cases,
    reader_split,
    run_operator,
    synchronize_device,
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
# The rollout scripts score one-step predictions instead of whole fields.
ROLLOUT_PROTOCOL = "rollout-one-step-v1"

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
        profile = self.normalizer.normalize(velocity, "velocity")
        parameters = torch.stack([
            self.normalizer.normalize(constants[..., index], name)
            for index, name in enumerate(BRANCH_CONSTANT_NAMES)
        ], dim=-1)
        tau, dtau = fourier_times(t_now, t_next, constants)
        return torch.cat((profile, parameters, tau.unsqueeze(-1), dtau.unsqueeze(-1)), dim=-1)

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


def evaluate_rollout_run(trainer, data, context, normalizer: ZScoreNormalizer,
                         data_dir: Path, n_radial: int, *, cases: int = 2,
                         max_cases: int | None = None,
                         eval_batch_size: int | None = DEFAULT_EVALUATION_BATCH_SIZE) -> EvaluationOutcome:
    """Score teacher-forced windows and recursive trajectories in physical units.

    ``inference_seconds`` measures pure batched autoregressive rollout forward
    execution on ``context.device``, separate from HDF5 trajectory loading,
    teacher-forced evaluation, denormalization, and metric aggregation. Full
    wall-clock time is stored in ``metadata["evaluation_seconds"]``.

    Trajectories are grouped by step count using lightweight length metadata
    and rolled out in bounded batches so host memory stays O(batch_size) plus
    the ``cases`` retained reconstructions.
    """
    from chem_operator.experiments import validate_positive_batch_size

    model = trainer.model.to(context.device).eval()
    batch_size = (
        validate_positive_batch_size(trainer.config["batch_size"], "batch_size")
        if eval_batch_size is None
        else validate_positive_batch_size(eval_batch_size, "eval_batch_size")
    )
    target = rollout_target(trainer.config, normalizer)
    one_step = StreamingRegressionMetrics()
    rollout = StreamingRegressionMetrics()
    reconstructions_by_pos: dict[int, dict[str, Any]] = {}
    eval_started = time.perf_counter()
    teacher_forced_inference_seconds = 0.0
    rollout_forward_seconds = 0.0
    rollout_loop_seconds = 0.0
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=batch_size):
            branch_in = batch["branch"].to(context.device)
            x_in = batch["x"].to(context.device)
            synchronize_device(context.device)
            tf_started = time.perf_counter()
            predicted = model(branch_in, x_in)
            synchronize_device(context.device)
            teacher_forced_inference_seconds += time.perf_counter() - tf_started
            predicted = target.decode(predicted.detach().cpu(), batch["current"])
            reference = normalizer.denormalize(batch["y"], "velocity")
            one_step.update(predicted, reference)

        raw = rollout_raw_dataset(data_dir, "test", full_trajectory=True, max_cases=max_cases)
        adapter = RolloutAdapter(raw, normalizer, n_radial)
        try:
            # Lightweight first pass: inspect only trajectory lengths so full
            # test trajectories are never retained simultaneously in memory.
            grouped: dict[int, list[int]] = {}
            first_steps: int | None = None
            recon_positions: set[int] = set()
            for pos in range(len(raw)):
                sample = raw[pos]
                r_coord = sample["output_coordinates"]["r"]
                if r_coord.numel() != n_radial:
                    raise ValueError("Test trajectory radial resolution differs from training resolution.")
                n_steps = int(sample["input_coordinates"]["t"].numel() + sample["output_coordinates"]["t"].numel())
                grouped.setdefault(n_steps, []).append(pos)
                if first_steps is None:
                    first_steps = n_steps
                if n_steps == first_steps and len(recon_positions) < cases:
                    recon_positions.add(pos)

            for n_steps, positions in grouped.items():
                for start in range(0, len(positions), batch_size):
                    chunk_positions = positions[start:start + batch_size]
                    chunk_items: list[dict[str, Any]] = []
                    for pos in chunk_positions:
                        sample = raw[pos]
                        constants = rollout_constants(sample)
                        r_coord = sample["output_coordinates"]["r"]
                        times = torch.cat((sample["input_coordinates"]["t"], sample["output_coordinates"]["t"]))
                        reference = torch.cat((sample["input_fields"]["velocity"], sample["output_fields"]["velocity"]))
                        chunk_items.append({
                            "pos": pos,
                            "case_index": sample["metadata"]["case_index"],
                            "constants": constants,
                            "r": r_coord,
                            "x": r_coord / constants[0],
                            "times": times,
                            "reference": reference,
                        })
                    constants_b = torch.stack([it["constants"] for it in chunk_items]).to(context.device)
                    x_b = torch.stack([it["x"] for it in chunk_items]).to(context.device)
                    times_b = torch.stack([it["times"] for it in chunk_items]).to(context.device)
                    current_b = torch.stack([it["reference"][0] for it in chunk_items]).to(context.device)
                    profiles_b = [current_b]
                    synchronize_device(context.device)
                    loop_started = time.perf_counter()
                    for step in range(1, n_steps):
                        branch_b = adapter.branch(
                            current_b, constants_b, times_b[:, step - 1], times_b[:, step]
                        )
                        synchronize_device(context.device)
                        fwd_started = time.perf_counter()
                        predicted_b = model(branch_b, x_b)
                        synchronize_device(context.device)
                        rollout_forward_seconds += time.perf_counter() - fwd_started
                        current_b = target.decode(predicted_b, current_b)
                        profiles_b.append(current_b)
                    synchronize_device(context.device)
                    rollout_loop_seconds += time.perf_counter() - loop_started
                    stacked = torch.stack(profiles_b, dim=1).detach().cpu()
                    for local_idx, item in enumerate(chunk_items):
                        prediction = stacked[local_idx]
                        reference = item["reference"]
                        rollout.update(prediction[1:], reference[1:])
                        if item["pos"] in recon_positions:
                            reconstructions_by_pos[item["pos"]] = {
                                "case_index": item["case_index"],
                                "reference": reference.unsqueeze(0).numpy(),
                                "prediction": prediction.unsqueeze(0).numpy(),
                                "t": item["times"].numpy(),
                                "r": item["r"].numpy(),
                            }
        finally:
            raw.close()

    arrays = {key: [] for key in ("case_ids", "reference", "prediction", "t", "r")}
    for pos in sorted(reconstructions_by_pos):
        rec = reconstructions_by_pos[pos]
        arrays["case_ids"].append(rec["case_index"])
        arrays["reference"].append(rec["reference"])
        arrays["prediction"].append(rec["prediction"])
        arrays["t"].append(rec["t"])
        arrays["r"].append(rec["r"])
    scores = {f"one_step_{key}": value for key, value in one_step.compute().items()}
    scores.update(rollout.compute())
    diagnostics = trainer.evaluate_losses(data, context)
    scores.update({key: value for key, value in diagnostics.items() if key.endswith("_loss")})
    evaluation_seconds = time.perf_counter() - eval_started
    return EvaluationOutcome(
        scores,
        {**{key: np.asarray(value) for key, value in arrays.items()},
         "labels": np.asarray(FIELD_NAMES), "coordinate_names": np.asarray(("t", "r"))},
        rollout_forward_seconds,
        metadata={
            "evaluation_seconds": evaluation_seconds,
            "rollout_loop_seconds": rollout_loop_seconds,
            "teacher_forced_inference_seconds": teacher_forced_inference_seconds,
            "inference_scope": "recursive_rollout_forward",
            "inference_batch_size": int(batch_size),
        },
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
    ``model(branch, x)`` one-step network."""

    def __init__(self, config: Mapping[str, Any], normalizer: ZScoreNormalizer,
                 n_radial: int, *, model_id: str,
                 model_builder: Callable[[Mapping[str, Any], int], nn.Module],
                 pod_metadata: Mapping[str, Any] | None = None):
        self.n_radial = n_radial
        self.model_id = model_id
        self.normalizer = normalizer
        self.model_builder = model_builder
        super().__init__(
            lambda cfg: self.model_builder(cfg, self.n_radial),
            config,
            batch_adapter=rollout_batch,
            loss_terms=[LossTerm("data_loss", lambda prediction, target, batch: F.mse_loss(prediction, target))],
            checkpoint_metric="relative_l2",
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
    norm_started = time.perf_counter()
    normalizer = fit_rollout_normalizer(args.data_dir, train_cases)
    normalizer_seconds = time.perf_counter() - norm_started
    raw = rollout_raw_dataset(args.data_dir, "train", max_cases=train_cases)
    try:
        n_radial = int(raw[0]["input_fields"]["velocity"].shape[-1])
    finally:
        raw.close()
    args.prep_timings = {"normalizer_seconds": normalizer_seconds}
    return normalizer, n_radial


def run_rollout_experiment(args, normalizer: ZScoreNormalizer, n_radial: int,
                           model_id: str, trainer_factory, search_space, *,
                           prep_timings: Mapping[str, float] | None = None) -> None:
    """Run the common tuning, training, and rollout evaluation workflow."""
    resolved_prep = dict(getattr(args, "prep_timings", None) or {})
    if prep_timings is not None:
        resolved_prep.update(prep_timings)
    run_operator(args, PROBLEM, OperatorExperiment(
        model_id=model_id,
        open_split=rollout_split_factory(args, normalizer, n_radial),
        make_trainer=trainer_factory,
        search_space=search_space,
        evaluate=lambda trainer, data, context: evaluate_rollout_run(
            trainer, data, context, normalizer, args.data_dir, n_radial,
            cases=args.plot_cases, max_cases=args.max_cases,
        ),
        tune_metric="best_valid_relative_l2",
        protocol=ROLLOUT_PROTOCOL,
    ), prep_timings=resolved_prep or None)


# ---------------------------------------------------------------------------
# PhysicsNeMo data/physics variants shared by the ``*_physics_*`` scripts.

PHYSICS_WEIGHT_KEYS = ("physics_weight", "constraint_weight")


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
    if prediction_normalized.shape[-2] < 3 or prediction_normalized.shape[-1] < 3:
        raise ValueError("Physics loss requires at least three points per axis.")

    velocity = normalizer.denormalize(
        prediction_normalized[:, 0], "velocity"
    )
    constants = batch["physics_constants"].to(
        device=velocity.device,
        dtype=velocity.dtype,
    )
    radius, length, viscosity, pressure_drop, density = constants.unbind(dim=1)
    steady_max_velocity = pressure_drop * radius.square() / (
        4.0 * viscosity * length
    )
    dimensionless_velocity = velocity / steady_max_velocity[:, None, None]

    time_values = batch["t"].to(device=velocity.device, dtype=velocity.dtype)
    radial_values = batch["r"].to(device=velocity.device, dtype=velocity.dtype)
    kinematic_viscosity = viscosity / density
    tau = kinematic_viscosity[:, None] * time_values / radius[:, None].square()
    x = radial_values / radius[:, None]

    radial_differences = x[:, 1:] - x[:, :-1]
    expected_dx = torch.as_tensor(
        radial_spacing,
        device=velocity.device,
        dtype=velocity.dtype,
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
    physics_loss = residual.square().mean()

    initial_loss = dimensionless_velocity[:, 0, :].square().mean()
    wall_loss = dimensionless_velocity[:, :, -1].square().mean()
    center_gradient = (
        -3.0 * dimensionless_velocity[:, :, 0]
        + 4.0 * dimensionless_velocity[:, :, 1]
        - dimensionless_velocity[:, :, 2]
    ) / (2.0 * expected_dx)
    constraint_loss = (
        initial_loss + wall_loss + center_gradient.square().mean()
    ) / 3.0
    return physics_loss, constraint_loss


def rollout_physics_losses(prediction: torch.Tensor, batch: Mapping[str, Any],
                           normalizer, informer: PhysicsInformer, *, pde_name: str,
                           radial_spacing: float,
                           target: RolloutTarget | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-time momentum residual and next-profile boundary conditions.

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
                    metric_adapter=None) -> OperatorTrainer:
    """Build the data/physics trainer shared by the PhysicsNeMo scripts.

    ``losses(prediction, batch, normalizer, informer, pde_name=, radial_spacing=)``
    returns the physics and constraint losses. The ``data`` variant zeroes both
    weights and skips the residuals while training; validation still reports them.
    ``metric_adapter(prediction, target, batch)`` defaults to denormalizing both
    as velocity states.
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
            batch["physics_loss"], batch["constraint_loss"] = losses(
                prediction, batch, normalizer, informer,
                pde_name=pde_name, radial_spacing=radial_spacing,
            )
        else:
            zero = prediction.new_zeros(())
            batch["physics_loss"], batch["constraint_loss"] = zero, zero
        return prediction

    options = {} if batch_adapter is None else {"batch_adapter": batch_adapter}
    return OperatorTrainer(
        build_model, config,
        forward_adapter=forward,
        loss_terms=[
            LossTerm("data_loss", lambda p, t, b: F.mse_loss(p, t)),
            LossTerm("physics_loss", lambda p, t, b: b["physics_loss"], float(config["physics_weight"]), physics=True),
            LossTerm("constraint_loss", lambda p, t, b: b["constraint_loss"], float(config["constraint_weight"]), physics=True),
        ],
        metric_adapter=metric_adapter or (
            lambda p, t, b: (normalizer.denormalize(p, "velocity"), normalizer.denormalize(t, "velocity"))
        ),
        checkpoint_metric="relative_l2",
        checkpoint_metadata=checkpoint_metadata,
        **options,
    )


def rollout_physics_trainer(build_model: Callable[[Mapping[str, Any]], nn.Module],
                            config: Mapping[str, Any], normalizer: ZScoreNormalizer, *,
                            informer: PhysicsInformer, pde_name: str, radial_spacing: float,
                            variant: str, checkpoint_metadata: Mapping[str, Any]) -> OperatorTrainer:
    """Build a rollout physics trainer for the config's ``target`` (``"state"`` or ``"delta"``).

    The data loss compares the model output with the encoded target (the
    normalized next profile, or the normalized one-step change). The physics
    losses and the metrics, including ``relative_l2`` that picks the kept epoch
    and ranks tuning trials, always use the decoded next profile, so state and
    delta trials are compared on the same scale. The target is read from the
    trainer's config, which a reloaded checkpoint restores.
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
        metric_adapter=metric_adapter,
    )
    return trainer


def physics_metrics(trainer, data, context):
    """Report the physics and constraint losses of a field evaluation."""
    losses = trainer.evaluate_losses(data, context)
    return {name: losses[name] for name in ("physics_loss", "constraint_loss")}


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
