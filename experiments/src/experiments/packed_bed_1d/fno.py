"""Tune and train a NeuralOperator FNO for packed-bed axial profiles."""

from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np
from neuralop.models import FNO
from ray import tune
import torch
from torch.utils.data import DataLoader, Dataset

from chem_operator.datasets import TrajectoryResamplingDataset
from chem_operator.experiments import (
    DEFAULT_EVALUATION_BATCH_SIZE,
    EvaluationOutcome,
    LossTerm,
    OperatorExperiment,
    OperatorTrainer,
    StreamingMultiFieldMetrics,
    parse_operator_args,
    measure_prediction_forward,
    reader_split,
    run_operator,
    split_max_cases,
)
from chem_operator.normalization import ZScoreNormalizer

from experiments.packed_bed_1d.common import (
    CONSTANTS,
    FIELDS,
    PIN_MEMORY,
    PROBLEM,
    RESAMPLE_POINTS,
    prepare_normalizer,
    raw_dataset,
)


MODEL_ID = "fno"
GRID_POINTS = RESAMPLE_POINTS
BED_LENGTH = 0.05


class PackedBedFNOAdapter(Dataset):
    """Broadcast inlet state and constants over a resampled axial grid."""

    def __init__(self, dataset: Dataset, normalizer: ZScoreNormalizer) -> None:
        if not len(dataset):
            raise ValueError("Packed-bed FNO dataset must contain a trajectory.")
        self.dataset = dataset
        self.normalizer = normalizer
        self.output_channels = sum(normalizer.means[name].numel() for name in FIELDS)
        self.input_channels = self.output_channels + len(CONSTANTS)
        self.labels = tuple(
            name if normalizer.means[name].numel() == 1 else f"{name}[{index}]"
            for name in FIELDS
            for index in range(normalizer.means[name].numel())
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        coordinate = torch.cat(
            (
                sample["input_coordinates"]["z"].reshape(-1),
                sample["output_coordinates"]["z"].reshape(-1),
            )
        )
        expected_grid = torch.linspace(
            0.0, BED_LENGTH, GRID_POINTS, dtype=coordinate.dtype
        )
        if coordinate.shape != (GRID_POINTS,) or not torch.allclose(
            coordinate, expected_grid, rtol=1e-6, atol=1e-7
        ):
            raise ValueError("Packed-bed trajectory must use the shared axial grid.")

        def fields(window: str, points: int) -> torch.Tensor:
            values = sample[f"{window}_fields"]
            if any(values[name].shape[0] != points for name in FIELDS):
                raise ValueError(f"Packed-bed {window} fields do not match the grid.")
            packed = torch.cat(
                tuple(values[name].reshape(points, -1) for name in FIELDS), dim=-1
            )
            if packed.shape != (points, self.output_channels):
                raise ValueError(f"Packed-bed {window} fields have wrong channels.")
            return packed

        initial_state = fields("input", 1).squeeze(0)
        target = torch.cat(
            (initial_state.unsqueeze(0), fields("output", GRID_POINTS - 1))
        )
        constants = torch.stack(
            tuple(sample["constant_inputs"][name].reshape(()) for name in CONSTANTS)
        )
        if not torch.isfinite(initial_state).all() or not torch.isfinite(target).all():
            raise ValueError("Packed-bed state contains NaN or infinity.")
        if not torch.isfinite(constants).all():
            raise ValueError("Packed-bed constants contain NaN or infinity.")

        normalized_input = torch.cat(
            (
                self.normalizer.normalize_flattened(initial_state, "variable"),
                self.normalizer.normalize_flattened(constants, "constant"),
            )
        )
        return {
            "x": normalized_input[:, None].expand(-1, GRID_POINTS),
            "y": self.normalizer.normalize_flattened(
                target, "variable"
            ).transpose(0, 1).contiguous(),
            "z": coordinate,
        }

    def denormalize_output(self, output: torch.Tensor) -> torch.Tensor:
        """Return physical values with axial position before channel."""
        if (
            output.ndim < 2
            or output.shape[-2:] != (self.output_channels, GRID_POINTS)
        ):
            raise ValueError("FNO output shape differs from packed-bed data.")
        return self.normalizer.denormalize_flattened(
            output.transpose(-2, -1), "variable"
        )


def resampled(raw: Dataset) -> TrajectoryResamplingDataset:
    """Resample one raw split onto the shared axial grid.

    The raw arrays are never preloaded: each case is one sample, so a cached
    split reads it once anyway, and the raw arrays are not needed after
    resampling.
    """
    return TrajectoryResamplingDataset(
        raw,
        coordinate_name="z",
        target_coordinate=torch.linspace(0.0, BED_LENGTH, GRID_POINTS),
    )


def model_from_config(
    config: Mapping[str, Any], device: torch.device, output_channels: int
) -> FNO:
    return FNO(
        n_modes=(int(config["modes"]),),
        in_channels=output_channels + len(CONSTANTS),
        out_channels=output_channels,
        hidden_channels=int(config["hidden_channels"]),
        n_layers=int(config["n_layers"]),
        positional_embedding="grid",
    ).to(device)


def search_space() -> dict[str, Any]:
    return {
        "modes": tune.choice([8, 16, 32]),
        "hidden_channels": tune.choice([32, 64]),
        "n_layers": tune.choice([3, 4, 5]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-6, 1e-4),
        "batch_size": tune.choice([16, 32, 64]),
    }


def relative_l2(
    prediction: torch.Tensor, target: torch.Tensor, _: Mapping[str, Any]
) -> torch.Tensor:
    error = torch.linalg.vector_norm((prediction - target).flatten(1), dim=1)
    reference = torch.linalg.vector_norm(target.flatten(1), dim=1)
    return (error / reference.clamp_min(1e-8)).mean()


def make_trainer(
    config: Mapping[str, Any], context: Any, normalizer: ZScoreNormalizer
) -> OperatorTrainer:
    output_channels = sum(normalizer.means[name].numel() for name in FIELDS)
    return OperatorTrainer(
        lambda values: model_from_config(values, context.device, output_channels),
        config,
        loss_terms=(
            LossTerm("normalized_relative_l2_loss", relative_l2),
            LossTerm("normalized_relative_l2", relative_l2, weight=0.0),
        ),
        checkpoint_metric="normalized_relative_l2",
        pin_memory=PIN_MEMORY,
        checkpoint_metadata={
            "normalizer": normalizer.state_dict(),
            "input_channels": output_channels + len(CONSTANTS),
            "output_channels": output_channels,
            "grid_points": GRID_POINTS,
            "grid_end_m": BED_LENGTH,
        },
    )


def evaluate(
    trainer: OperatorTrainer,
    data: PackedBedFNOAdapter,
    context: Any,
    *,
    reconstruction_cases: int = 2,
    batch_size: int | None = DEFAULT_EVALUATION_BATCH_SIZE,
) -> EvaluationOutcome:
    """Score the full test set and save bounded plot arrays."""
    if reconstruction_cases < 1:
        raise ValueError("reconstruction_cases must be positive.")
    if trainer.model is None:
        raise RuntimeError("Train or load an FNO before evaluation.")
    from chem_operator.experiments import (
        validate_positive_batch_size,
    )

    raw_batch_size = trainer.config["batch_size"] if batch_size is None else batch_size
    resolved_batch_size = validate_positive_batch_size(raw_batch_size)
    metrics = StreamingMultiFieldMetrics(data.labels, channel_axis=-1)
    arrays: dict[str, list[Any]] = {
        "case_ids": [],
        "coordinates": [],
        "reference": [],
        "prediction": [],
    }
    eval_started = time.perf_counter()
    predicted, inference_seconds, predict_seconds, inference_scope = (
        measure_prediction_forward(
            trainer,
            data,
            context,
            batch_size=resolved_batch_size,
        )
    )
    loader = DataLoader(data, batch_size=resolved_batch_size)
    offset = 0
    for batch in loader:
        count = len(batch["y"])
        pred_norm = predicted[offset : offset + count]
        ref_norm = batch["y"]
        prediction = data.denormalize_output(pred_norm)
        reference = data.denormalize_output(ref_norm)
        metrics.update(
            prediction,
            reference,
            normalized_prediction=pred_norm,
            normalized_target=ref_norm,
            normalized_channel_axis=1,
        )
        take = min(reconstruction_cases - len(arrays["case_ids"]), count)
        for index in range(max(0, take)):
            arrays["case_ids"].append(offset + index)
            arrays["coordinates"].append(batch["z"][index].numpy())
            arrays["reference"].append(reference[index].numpy())
            arrays["prediction"].append(prediction[index].numpy())
        offset += count
    evaluation_seconds = time.perf_counter() - eval_started
    return EvaluationOutcome(
        metrics=metrics.compute(),
        reconstructions={
            **{name: np.asarray(values) for name, values in arrays.items()},
            "labels": np.asarray(data.labels),
        },
        inference_seconds=inference_seconds,
        metadata={
            "evaluation_seconds": evaluation_seconds,
            "predict_wall_seconds": predict_seconds,
            "inference_scope": inference_scope,
            "inference_batch_size": resolved_batch_size,
        },
    )


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__)
    norm_started = time.perf_counter()
    normalizer = prepare_normalizer(args)
    prep_timings = {"normalizer_seconds": time.perf_counter() - norm_started}

    def open_split(split, cache):
        return reader_split(
            lambda: raw_dataset(args.data_dir, split, max_cases=split_max_cases(args, split)),
            lambda raw: PackedBedFNOAdapter(resampled(raw), normalizer),
            cache=cache,
        )

    def evaluate_run(trainer, data, context):
        return evaluate(trainer, data, context, reconstruction_cases=args.plot_cases)

    run_operator(args, PROBLEM, prep_timings=prep_timings, experiment=OperatorExperiment(
        model_id=MODEL_ID,
        open_split=open_split,
        make_trainer=lambda config, context: make_trainer(config, context, normalizer),
        search_space=search_space(),
        evaluate=evaluate_run,
        tune_metric="best_valid_normalized_relative_l2",
    ))


if __name__ == "__main__":
    main()
