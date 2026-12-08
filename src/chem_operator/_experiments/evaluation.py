"""Shared DeepONet configuration and held-out evaluation helpers."""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch

from .._models.deeponet import DeepONetTrainingConfig
from .._normalization.base import Normalizer
from .device import synchronize_device
from .metrics import StreamingRegressionMetrics
from .trainers import DeepONetTrainer
from .types import EvaluationOutcome, RunContext

DEFAULT_EVALUATION_BATCH_SIZE = 16


def validate_positive_batch_size(value: Any, name: str = "batch_size") -> int:
    """Validate a positive non-boolean integer batch size."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer, got {type(value).__name__}.")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive.")
    return result


def validate_non_negative_timing(value: Any, name: str) -> float:
    """Validate a finite non-negative non-boolean timing value in seconds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a finite non-negative number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return result


def accepts_batch_size_kwarg(fn: Callable[..., Any]) -> bool:
    """Return True when ``fn`` accepts a ``batch_size`` keyword argument."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("batch_size")
    if param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def call_trainer_predict(
    trainer: Any,
    data: Any,
    context: RunContext,
    *,
    batch_size: int | None = None,
) -> Any:
    """Invoke ``trainer.predict`` forwarding ``batch_size`` only when accepted."""
    if batch_size is not None:
        validated = validate_positive_batch_size(batch_size)
        if accepts_batch_size_kwarg(trainer.predict):
            return trainer.predict(data, context, batch_size=validated)
    return trainer.predict(data, context)


def _call_predict_with_optional_batch_size(
    predict_fn: Callable[..., Any],
    trainer: Any,
    data: Any,
    context: RunContext,
    batch_size: int | None,
) -> Any:
    if batch_size is not None:
        validated = validate_positive_batch_size(batch_size)
        if accepts_batch_size_kwarg(predict_fn):
            return predict_fn(trainer, data, context, batch_size=validated)
    return predict_fn(trainer, data, context)


def measure_prediction_forward(
    trainer: Any,
    predict_fn: Callable[..., Any],
    data: Any,
    context: RunContext,
    *,
    batch_size: int | None = None,
) -> tuple[Any, float, float, str]:
    """Run ``predict_fn`` and return ``(prediction, inference_s, wall_s, scope)``.

    When ``trainer`` populates a valid finite non-negative
    ``_last_predict_forward_seconds`` during ``predict_fn``, returns that
    forward-only measurement with ``scope="model_forward"``. Otherwise falls
    back to synchronized wall-clock duration with ``scope="predict_wall"`` so
    bundled data-loading or transfer overhead is never mislabeled as pure model
    forward execution.
    """
    if hasattr(trainer, "_last_predict_forward_seconds"):
        trainer._last_predict_forward_seconds = None
    synchronize_device(context.device)
    started = time.perf_counter()
    predicted = _call_predict_with_optional_batch_size(
        predict_fn, trainer, data, context, batch_size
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
    forwarded = validated_batch_size is not None and accepts_batch_size_kwarg(trainer.predict)
    normalized_prediction, inference_seconds, predict_seconds, inference_scope = (
        measure_prediction_forward(
            trainer,
            call_trainer_predict,
            data,
            context,
            batch_size=validated_batch_size,
        )
    )
    if forwarded:
        resolved_batch_size: int | None = validated_batch_size
    elif validated_batch_size is None:
        cfg_bs = getattr(getattr(trainer, "config", None), "batch_size", None)
        resolved_batch_size = (
            validate_positive_batch_size(cfg_bs) if cfg_bs is not None else None
        )
    else:
        resolved_batch_size = None
    normalized_reference = torch.stack(
        [torch.as_tensor(data[index]["target"]) for index in range(len(data))]
    )
    prediction = normalizer.denormalize_flattened(normalized_prediction, "variable")
    reference = normalizer.denormalize_flattened(normalized_reference, "variable")
    metrics = StreamingRegressionMetrics()
    metrics.update(prediction, reference)
    count = min(reconstruction_cases, len(data))
    first = data[0]
    coordinates = np.stack(
        [np.asarray(data[index]["coordinate"]) for index in range(count)]
    )
    evaluation_seconds = time.perf_counter() - eval_started
    return EvaluationOutcome(
        metrics=metrics.compute(),
        reconstructions={
            "case_ids": np.arange(count),
            "coordinates": coordinates,
            "reference": reference[:count].detach().cpu().numpy(),
            "prediction": prediction[:count].detach().cpu().numpy(),
            "labels": np.asarray(tuple(str(value) for value in first["labels"])),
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
