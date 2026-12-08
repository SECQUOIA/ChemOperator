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


def _call_predict_with_optional_batch_size(
    predict_fn: Callable[..., Any],
    trainer: Any,
    data: Any,
    context: RunContext,
    batch_size: int | None,
) -> Any:
    if batch_size is not None:
        try:
            sig = inspect.signature(predict_fn)
            if "batch_size" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return predict_fn(trainer, data, context, batch_size=int(batch_size))
        except (TypeError, ValueError):
            pass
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
    display_every: int = 1,
) -> DeepONetTrainingConfig:
    """Build a :class:`DeepONetTrainingConfig` from a hyperparameter mapping."""
    return DeepONetTrainingConfig(
        epochs=int(config["epochs"]),
        batch_size=int(config["batch_size"]),
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        loss=str(config["loss"]),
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
    if batch_size is not None and int(batch_size) < 1:
        raise ValueError("batch_size must be positive.")
    eval_started = time.perf_counter()

    def _predict_adapter(tr: Any, ds: Any, ctx: RunContext, *, batch_size: int | None = None) -> Any:
        if batch_size is not None:
            try:
                sig = inspect.signature(tr.predict)
                if "batch_size" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    return tr.predict(ds, ctx, batch_size=int(batch_size))
            except (TypeError, ValueError):
                pass
        return tr.predict(ds, ctx)

    normalized_prediction, inference_seconds, predict_seconds, inference_scope = (
        measure_prediction_forward(
            trainer,
            _predict_adapter,
            data,
            context,
            batch_size=batch_size,
        )
    )
    resolved_batch_size = (
        int(batch_size)
        if batch_size is not None
        else int(getattr(getattr(trainer, "config", None), "batch_size", DEFAULT_EVALUATION_BATCH_SIZE))
    )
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
