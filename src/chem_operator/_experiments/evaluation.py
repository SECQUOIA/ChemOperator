"""Shared DeepONet configuration and held-out evaluation helpers."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch

from .._models.deeponet import DeepONetTrainingConfig
from .._normalization.base import Normalizer
from .device import synchronize_device
from .metrics import StreamingMultiFieldMetrics
from .trainers import DeepONetTrainer, validate_positive_batch_size
from .types import EvaluationOutcome, RunContext

DEFAULT_EVALUATION_BATCH_SIZE = 16


def validate_non_negative_timing(value: Any, name: str) -> float:
    """Validate a finite non-negative non-boolean timing value in seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite non-negative number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return result


def measure_prediction_forward(
    trainer: Any,
    data: Any,
    context: RunContext,
    *,
    batch_size: int | None = DEFAULT_EVALUATION_BATCH_SIZE,
    predict: Callable[..., Any] | None = None,
) -> tuple[Any, float, float, str]:
    """Return prediction, forward seconds, wall seconds, and timing scope.

    Custom ``predict(trainer, data, context)`` callbacks own their batch sizing.
    The standard path passes ``batch_size`` directly to the trainer.
    When ``trainer`` populates a valid finite non-negative
    ``_last_predict_forward_seconds`` during prediction, returns that
    forward-only measurement with ``scope="model_forward"``. Otherwise falls
    back to synchronized wall-clock duration with ``scope="predict_wall"`` so
    bundled data-loading or transfer overhead is never mislabeled as pure model
    forward execution.
    """
    if hasattr(trainer, "_last_predict_forward_seconds"):
        trainer._last_predict_forward_seconds = None
    synchronize_device(context.device)
    started = time.perf_counter()
    predicted = (
        trainer.predict(data, context, batch_size=batch_size)
        if predict is None else predict(trainer, data, context)
    )
    synchronize_device(context.device)
    wall_seconds = time.perf_counter() - started
    measured = getattr(trainer, "_last_predict_forward_seconds", None)
    if (
        not isinstance(measured, bool)
        and isinstance(measured, (int, float))
        and math.isfinite(float(measured))
        and float(measured) >= 0.0
    ):
        return predicted, float(measured), wall_seconds, "model_forward"
    return predicted, wall_seconds, wall_seconds, "predict_wall"


def deeponet_training_config(
    config: Mapping[str, Any],
    *,
    display_every: int = 10,
) -> DeepONetTrainingConfig:
    """Build a :class:`DeepONetTrainingConfig` from a hyperparameter mapping."""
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
    batch_size: int | None = DEFAULT_EVALUATION_BATCH_SIZE,
) -> EvaluationOutcome:
    if reconstruction_cases < 1:
        raise ValueError("reconstruction_cases must be positive.")
    validated_batch_size = (
        validate_positive_batch_size(batch_size) if batch_size is not None else None
    )
    eval_started = time.perf_counter()
    normalized_prediction, inference_seconds, predict_seconds, inference_scope = (
        measure_prediction_forward(trainer, data, context, batch_size=validated_batch_size)
    )
    resolved_batch_size = validated_batch_size
    if resolved_batch_size is None:
        configured = getattr(getattr(trainer, "config", None), "batch_size", None)
        resolved_batch_size = validate_positive_batch_size(configured) if configured is not None else None
    normalized_reference = torch.stack(
        [torch.as_tensor(data[index]["target"]) for index in range(len(data))]
    )
    prediction = normalizer.denormalize_flattened(normalized_prediction, "variable")
    reference = normalizer.denormalize_flattened(normalized_reference, "variable")
    first = data[0]
    labels = tuple(str(value) for value in first["labels"])
    metric_prediction = prediction
    metric_reference = reference
    metric_norm_prediction = normalized_prediction
    metric_norm_reference = normalized_reference
    if len(labels) == 1:
        pred_needs_channel = metric_prediction.ndim == 2 and (
            metric_prediction.shape[-1] != 1 or metric_norm_prediction.ndim == 3
        )
        norm_needs_channel = metric_norm_prediction.ndim == 2 and (
            metric_norm_prediction.shape[-1] != 1 or metric_prediction.ndim == 3
        )
        if pred_needs_channel:
            metric_prediction = metric_prediction.unsqueeze(-1)
            metric_reference = metric_reference.unsqueeze(-1)
        if norm_needs_channel:
            metric_norm_prediction = metric_norm_prediction.unsqueeze(-1)
            metric_norm_reference = metric_norm_reference.unsqueeze(-1)
    if metric_prediction.ndim < 2 or metric_prediction.shape[-1] != len(labels):
        raise ValueError(
            f"DeepONet output shape {tuple(prediction.shape)} does not match "
            f"labels {labels!r}."
        )
    multi = StreamingMultiFieldMetrics(labels, channel_axis=-1)
    multi.update(
        metric_prediction,
        metric_reference,
        normalized_prediction=metric_norm_prediction,
        normalized_target=metric_norm_reference,
    )
    computed_metrics = multi.compute()
    count = min(reconstruction_cases, len(data))
    coordinates = np.stack(
        [np.asarray(data[index]["coordinate"]) for index in range(count)]
    )
    evaluation_seconds = time.perf_counter() - eval_started
    return EvaluationOutcome(
        metrics=computed_metrics,
        reconstructions={
            "case_ids": np.arange(count),
            "coordinates": coordinates,
            "reference": reference[:count].detach().cpu().numpy(),
            "prediction": prediction[:count].detach().cpu().numpy(),
            "labels": np.asarray(labels),
        },
        inference_seconds=inference_seconds,
        metadata={
            "evaluation_seconds": evaluation_seconds,
            "predict_wall_seconds": predict_seconds,
            "inference_scope": inference_scope,
            "inference_batch_size": resolved_batch_size,
        },
    )


__all__ = [
    "DEFAULT_EVALUATION_BATCH_SIZE",
    "deeponet_training_config",
    "evaluate_deeponet",
    "measure_prediction_forward",
]
