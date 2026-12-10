"""Reusable physical-unit evaluators and configuration adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from chem_operator._models.deeponet import DeepONetTrainingConfig
from chem_operator._normalization.base import Normalizer

from .device import ForwardTimer
from .metrics import StreamingMultiFieldMetrics
from .trainers import DeepONetTrainer
from .types import EvaluationOutcome, RunContext

# Inference is timed at one batch size for every model, so tuned training batch
# sizes don't confound latency comparisons.
DEFAULT_EVALUATION_BATCH_SIZE = 16


def deeponet_training_config(
    config: Mapping[str, Any],
    *,
    display_every: int = 10,
) -> DeepONetTrainingConfig:
    return DeepONetTrainingConfig(
        loss=str(config.get("loss", "relative_l2")),
        epochs=max(1, int(config["epochs"])),
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
        batch_size=int(config["batch_size"]),
        width=int(config["width"]),
        latent_width=int(config["latent_width"]),
        branch_hidden_layers=int(config.get("branch_hidden_layers", 2)),
        trunk_hidden_layers=int(config.get("trunk_hidden_layers", 2)),
        activation=str(config["activation"]),
        display_every=display_every,
        seed=int(config["seed"]),
    )


def evaluate_deeponet(
    trainer: DeepONetTrainer,
    data: Any,
    context: RunContext,
    *,
    normalizer: Normalizer,
    reconstruction_cases: int = 2,
) -> EvaluationOutcome:
    if reconstruction_cases < 1:
        raise ValueError("reconstruction_cases must be positive.")
    timer = ForwardTimer(context.device)
    normalized_prediction = trainer.predict(data, context, batch_size=DEFAULT_EVALUATION_BATCH_SIZE, timer=timer)
    normalized_reference = torch.stack(
        [torch.as_tensor(data[index]["target"]) for index in range(len(data))]
    )
    prediction = normalizer.denormalize_flattened(normalized_prediction, "variable")
    reference = normalizer.denormalize_flattened(normalized_reference, "variable")
    first = data[0]
    labels = tuple(str(value) for value in first["labels"])
    if prediction.ndim < 2 or prediction.shape[-1] != len(labels):
        raise ValueError(
            f"DeepONet output shape {tuple(prediction.shape)} does not match "
            f"labels {labels!r}."
        )
    multi = StreamingMultiFieldMetrics(labels, channel_axis=-1)
    multi.update(
        prediction,
        reference,
        normalized_prediction=normalized_prediction,
        normalized_target=normalized_reference,
    )
    computed_metrics = multi.compute()
    count = min(reconstruction_cases, len(data))
    coordinates = np.stack(
        [np.asarray(data[index]["coordinate"]) for index in range(count)]
    )
    return EvaluationOutcome(
        metrics=computed_metrics,
        reconstructions={
            "case_ids": np.arange(count),
            "coordinates": coordinates,
            "reference": reference[:count].detach().cpu().numpy(),
            "prediction": prediction[:count].detach().cpu().numpy(),
            "labels": np.asarray(labels),
        },
        inference_seconds=timer.seconds,
    )


__all__ = ["DEFAULT_EVALUATION_BATCH_SIZE", "deeponet_training_config", "evaluate_deeponet"]
