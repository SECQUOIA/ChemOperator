"""Tune and train a NeuralOperator FNO for PFR-chain axial profiles."""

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
from chem_operator.normalization import ZScoreNormalizer

from experiments.pfr.common import (
    CONSTANTS,
    PIN_MEMORY,
    PROBLEM,
    prepare_normalizer,
    raw_dataset,
)


MODEL_ID = "fno"
# Points per case after striding: n_steps // COORDINATE_STRIDE + 1 = 200 // 2 + 1.
# Change it with COORDINATE_STRIDE; the adapter rejects any other grid size.
GRID_POINTS = 101


class PFRFNOAdapter(Dataset):
    """Broadcast inlet state and case constants over the shared axial grid."""

    def __init__(self, dataset: Dataset, normalizer: ZScoreNormalizer) -> None:
        if not len(dataset):
            raise ValueError("PFR FNO dataset must contain at least one trajectory.")
        self.dataset = dataset
        self.normalizer = normalizer
        self.n_species = int(normalizer.means["X"].numel())
        self.output_channels = self.n_species + 3
        self.input_channels = self.output_channels + len(CONSTANTS)
        self.labels = (
            ("T", "P")
            + tuple(f"X[{index}]" for index in range(self.n_species))
            + ("velocity",)
        )
        self.grid = self._coordinate(dataset[0])

    @staticmethod
    def _coordinate(sample: Mapping[str, Any]) -> torch.Tensor:
        inlet = sample["input_coordinates"]["z"].reshape(-1)
        future = sample["output_coordinates"]["z"].reshape(-1)
        coordinate = torch.cat((inlet, future))
        if (
            inlet.numel() != 1
            or coordinate.numel() != GRID_POINTS
            or not torch.isfinite(coordinate).all()
            or not torch.all(coordinate[1:] > coordinate[:-1])
        ):
            raise ValueError(
                f"PFR trajectory does not have a valid {GRID_POINTS}-point axial grid."
            )
        return coordinate

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        coordinate = self._coordinate(sample)
        if not torch.allclose(coordinate, self.grid, rtol=1e-6, atol=1e-12):
            raise ValueError("PFR FNO trajectories must use the same axial grid.")

        inlet = sample["input_fields"]
        future = sample["output_fields"]
        if any(tuple(inlet[name].shape) != (1,) for name in ("T", "P", "velocity")):
            raise ValueError("PFR inlet scalar fields must each contain one value.")
        if tuple(inlet["X"].shape) != (1, self.n_species):
            raise ValueError("PFR inlet species count differs from the normalizer.")
        if any(
            tuple(future[name].shape) != (GRID_POINTS - 1,)
            for name in ("T", "P", "velocity")
        ) or tuple(future["X"].shape) != (GRID_POINTS - 1, self.n_species):
            raise ValueError("PFR future fields do not match the FNO grid or channels.")

        initial_state = torch.cat(
            (inlet["T"], inlet["P"], inlet["X"].reshape(-1), inlet["velocity"])
        )
        future_state = torch.cat(
            (
                future["T"].unsqueeze(-1),
                future["P"].unsqueeze(-1),
                future["X"],
                future["velocity"].unsqueeze(-1),
            ),
            dim=-1,
        )
        target = torch.cat((initial_state.unsqueeze(0), future_state), dim=0)
        constants = torch.stack(
            tuple(sample["constant_inputs"][name].reshape(()) for name in CONSTANTS)
        )
        if not torch.isfinite(initial_state).all() or not torch.isfinite(target).all():
            raise ValueError("PFR state contains NaN or infinity.")
        if not torch.isfinite(constants).all():
            raise ValueError("PFR constants contain NaN or infinity.")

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
        if output.ndim < 2 or output.shape[-2:] != (self.output_channels, GRID_POINTS):
            raise ValueError("FNO output shape differs from PFR data.")
        return self.normalizer.denormalize_flattened(
            output.transpose(-2, -1), "variable"
        )


def model_from_config(
    config: Mapping[str, Any], device: torch.device, n_species: int
) -> FNO:
    return FNO(
        n_modes=(int(config["modes"]),),
        in_channels=n_species + 3 + len(CONSTANTS),
        out_channels=n_species + 3,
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
        "batch_size": tune.choice([8, 16, 32]),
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
            "input_channels": n_species + 3 + len(CONSTANTS),
            "output_channels": n_species + 3,
            "grid_points": GRID_POINTS,
        },
    )


def evaluate(
    trainer: OperatorTrainer,
    data: PFRFNOAdapter,
    context: Any,
    *,
    reconstruction_cases: int = 2,
    batch_size: int | None = DEFAULT_EVALUATION_BATCH_SIZE,
) -> EvaluationOutcome:
    """Score the full test set and save bounded DeepONet-layout plot arrays."""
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
            lambda: raw_dataset(args.data_dir, split, preload=cache, max_cases=split_max_cases(args, split)),
            lambda raw: PFRFNOAdapter(raw, normalizer),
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
