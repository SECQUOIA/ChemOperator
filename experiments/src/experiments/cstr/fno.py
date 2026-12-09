"""Tune and train a NeuralOperator FNO for full CSTR trajectories."""

from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np
from neuralop.models import FNO
from ray import tune
import torch
from torch.utils.data import DataLoader, Dataset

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
from chem_operator.models import relative_l2_loss
from chem_operator.normalization import ZScoreNormalizer

from experiments.cstr.common import (
    LOG_TIME_POINTS,
    PIN_MEMORY,
    PROBLEM,
    prepare_normalizer,
    raw_dataset,
)


MODEL_ID = "fno"


class CSTRFNOAdapter(Dataset):
    """Broadcast the normalized initial state over the shared log-time grid."""

    def __init__(self, dataset: Dataset, normalizer: ZScoreNormalizer) -> None:
        self.dataset = dataset
        self.normalizer = normalizer
        self.n_species = int(normalizer.means["X"].numel())
        self.labels = ("T", "P") + tuple(
            f"X[{index}]" for index in range(self.n_species)
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        initial = torch.cat(
            (
                sample["input_fields"]["T"][-1:].reshape(-1),
                sample["input_fields"]["P"][-1:].reshape(-1),
                sample["input_fields"]["X"][-1].reshape(-1),
            )
        )
        future = torch.cat(
            (
                sample["output_fields"]["T"].reshape(-1, 1),
                sample["output_fields"]["P"].reshape(-1, 1),
                sample["output_fields"]["X"],
            ),
            dim=-1,
        )
        target = torch.cat((initial.unsqueeze(0), future), dim=0)
        coordinate = torch.cat(
            (
                sample["input_coordinates"]["t"].reshape(-1)[-1:],
                sample["output_coordinates"]["t"].reshape(-1),
            )
        )
        if (
            initial.numel() != self.n_species + 2
            or target.shape != (LOG_TIME_POINTS, self.n_species + 2)
            or coordinate.numel() != LOG_TIME_POINTS
        ):
            raise ValueError("CSTR trajectory does not match the shared FNO grid.")
        state = self.normalizer.normalize_flattened(initial, "variable")
        coefficient = self.normalizer.normalize(
            sample["constant_inputs"]["heat_transfer_coefficient"],
            "heat_transfer_coefficient",
        ).reshape(1)
        inputs = torch.cat((state, coefficient)).unsqueeze(-1)
        return {
            "x": inputs.expand(-1, LOG_TIME_POINTS),
            "y": self.normalizer.normalize_flattened(
                target, "variable"
            ).transpose(0, 1).contiguous(),
            "t": coordinate,
        }

    def denormalize_output(self, output: torch.Tensor) -> torch.Tensor:
        """Return physical values with time before channel."""
        if output.shape[-2] != self.n_species + 2:
            raise ValueError("FNO output channel count differs from CSTR data.")
        return self.normalizer.denormalize_flattened(
            output.transpose(-2, -1), "variable"
        )


def model_from_config(
    config: Mapping[str, Any], device: torch.device, n_species: int
) -> FNO:
    return FNO(
        n_modes=(int(config["modes"]),),
        in_channels=n_species + 3,
        out_channels=n_species + 2,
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
        "batch_size": tune.choice([4, 8, 16]),
    }


def relative_l2(
    prediction: torch.Tensor, target: torch.Tensor, _: Mapping[str, Any]
) -> torch.Tensor:
    return relative_l2_loss(prediction, target, eps=1e-8)


def make_trainer(
    config: Mapping[str, Any],
    context: Any,
    normalizer: ZScoreNormalizer,
) -> OperatorTrainer:
    n_species = int(normalizer.means["X"].numel())
    return OperatorTrainer(
        lambda values: model_from_config(values, context.device, n_species),
        config,
        loss_terms=(
            LossTerm("normalized_relative_l2_loss", relative_l2),
            LossTerm("normalized_relative_l2", relative_l2, weight=0.0),
        ),
        checkpoint_metric="normalized_relative_l2",
        pin_memory=PIN_MEMORY,
        checkpoint_metadata={
            "normalizer": normalizer.state_dict(),
            "input_channels": n_species + 3,
            "output_channels": n_species + 2,
            "time_points": LOG_TIME_POINTS,
        },
    )


def evaluate(
    trainer: OperatorTrainer,
    data: CSTRFNOAdapter,
    context: Any,
    *,
    reconstruction_cases: int = 2,
    batch_size: int | None = DEFAULT_EVALUATION_BATCH_SIZE,
) -> EvaluationOutcome:
    """Score the full test set and retain bounded DeepONet-layout plot arrays."""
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
            arrays["coordinates"].append(batch["t"][index].numpy())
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
            lambda raw: CSTRFNOAdapter(raw, normalizer),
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
