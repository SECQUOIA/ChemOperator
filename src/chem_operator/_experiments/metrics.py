"""Long-form history events and streaming shared regression metrics."""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Iterator

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class MetricEvent:
    """One row in a model-agnostic, long-form training history."""

    epoch: int
    split: str
    metric: str
    value: float

    def __post_init__(self) -> None:
        if self.epoch < 1:
            raise ValueError("metric event epoch must be positive.")
        if not self.split or not self.metric:
            raise ValueError("metric event split and metric must be non-empty.")
        if not math.isfinite(float(self.value)):
            raise ValueError("metric event value must be finite.")

    def to_dict(self) -> dict[str, int | str | float]:
        return asdict(self)


class History:
    """Append-only collector for named metric events."""

    def __init__(self) -> None:
        self._events: list[MetricEvent] = []

    def record(self, epoch: int, split: str, metric: str, value: float) -> None:
        self._events.append(MetricEvent(epoch, split, metric, float(value)))

    def extend(self, events: list[MetricEvent]) -> None:
        self._events.extend(events)

    @property
    def events(self) -> tuple[MetricEvent, ...]:
        return tuple(self._events)

    def values(self, *, split: str, metric: str) -> tuple[float, ...]:
        return tuple(
            event.value
            for event in self._events
            if event.split == split and event.metric == metric
        )


@dataclass(slots=True)
class StreamingRegressionMetrics:
    """Accumulate shared physical-space metrics without retaining predictions.

    ``relative_l2`` is the pooled norm ratio across all observations, rather
    than the mean per-case ratio returned by ``models.relative_l2_loss``.
    """

    # The keys of compute(), known before any observation (trainers declare them).
    NAMES: ClassVar[tuple[str, ...]] = ("rmse", "relative_l2", "max_absolute_error")

    count: int = 0
    squared_error: float = 0.0
    reference_squared: float = 0.0
    max_absolute_error: float = 0.0

    def update(
        self,
        prediction: np.ndarray | torch.Tensor,
        target: np.ndarray | torch.Tensor,
    ) -> None:
        predicted = _as_float64_numpy(prediction)
        reference = _as_float64_numpy(target)
        if predicted.shape != reference.shape:
            raise ValueError(
                "prediction and target must have identical shapes; "
                f"received {predicted.shape} and {reference.shape}."
            )
        if predicted.size == 0:
            return
        if not np.isfinite(predicted).all() or not np.isfinite(reference).all():
            raise ValueError("prediction and target must contain only finite values.")
        error = predicted - reference
        self.count += error.size
        self.squared_error += float(np.sum(error * error))
        self.reference_squared += float(np.sum(reference * reference))
        self.max_absolute_error = max(
            self.max_absolute_error,
            float(np.max(np.abs(error))),
        )

    def merge(self, other: StreamingRegressionMetrics) -> None:
        if other.count == 0:
            return
        self.count += other.count
        self.squared_error += other.squared_error
        self.reference_squared += other.reference_squared
        self.max_absolute_error = max(self.max_absolute_error, other.max_absolute_error)

    def compute(self) -> dict[str, float]:
        if self.count == 0:
            raise RuntimeError("No observations have been accumulated.")
        return {
            "rmse": math.sqrt(self.squared_error / self.count),
            "relative_l2": math.sqrt(
                self.squared_error / max(self.reference_squared, 1.0e-30)
            ),
            "max_absolute_error": self.max_absolute_error,
        }


def _as_float64_numpy(value: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.float64).numpy()
    return np.asarray(value, dtype=np.float64)


class StreamingMultiFieldMetrics:
    """Vectorized physical-space and normalized-space multi-field regression metrics.

    Computes three canonical metric families across all fields:
    - Pooled physical ``rmse``, ``pooled_physical_relative_l2`` (with
      backward-compatible alias ``relative_l2``), and ``max_absolute_error``.
    - Per-field physical ``<label>/rmse``, ``<label>/relative_l2``, and
      ``<label>/max_absolute_error``.
    - Mean per-case ``normalized_relative_l2`` and per-field
      ``normalized_relative_l2_<label>`` whenever normalized tensors are
      supplied via ``normalized_prediction`` and ``normalized_target``.
    """

    def __init__(
        self,
        labels: tuple[str, ...] | list[str],
        *,
        channel_axis: int = 1,
        eps: float = 1.0e-8,
    ) -> None:
        self.labels = tuple(str(label) for label in labels)
        if not self.labels:
            raise ValueError("labels must be non-empty.")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must be unique.")
        if eps <= 0 or not math.isfinite(eps):
            raise ValueError("eps must be finite and positive.")
        self.channel_axis = int(channel_axis)
        self.eps = float(eps)

        n_fields = len(self.labels)
        self._pooled = StreamingRegressionMetrics()
        self._field_count = np.zeros(n_fields, dtype=np.int64)
        self._field_sq_err = np.zeros(n_fields, dtype=np.float64)
        self._field_ref_sq = np.zeros(n_fields, dtype=np.float64)
        self._field_max_abs = np.zeros(n_fields, dtype=np.float64)

        self._norm_case_count = 0
        self._norm_case_sum = 0.0
        self._norm_field_sum = np.zeros(n_fields, dtype=np.float64)
        self._has_normalized: bool | None = None

    def _to_channel_second(
        self, arr: np.ndarray, *, name: str, channel_axis: int
    ) -> np.ndarray:
        if arr.ndim < 2:
            raise ValueError(f"{name} must have at least 2 dimensions; got {arr.shape}.")
        if channel_axis < -arr.ndim or channel_axis >= arr.ndim:
            raise ValueError(
                f"channel_axis {channel_axis} is out of bounds for {name} "
                f"with {arr.ndim} dimensions."
            )
        axis = channel_axis + arr.ndim if channel_axis < 0 else channel_axis
        if axis == 0:
            raise ValueError("channel_axis cannot refer to the batch axis 0.")
        moved = np.moveaxis(arr, axis, 1)
        if moved.shape[1] != len(self.labels):
            raise ValueError(
                f"{name} channel count ({moved.shape[1]}) does not match "
                f"len(labels) ({len(self.labels)})."
            )
        return moved

    def update(
        self,
        prediction: np.ndarray | torch.Tensor,
        target: np.ndarray | torch.Tensor,
        *,
        normalized_prediction: np.ndarray | torch.Tensor | None = None,
        normalized_target: np.ndarray | torch.Tensor | None = None,
        normalized_channel_axis: int | None = None,
    ) -> None:
        pred_np = _as_float64_numpy(prediction)
        ref_np = _as_float64_numpy(target)
        if pred_np.shape != ref_np.shape:
            raise ValueError(
                "prediction and target must have identical shapes; "
                f"received {pred_np.shape} and {ref_np.shape}."
            )
        if (normalized_prediction is None) != (normalized_target is None):
            raise ValueError(
                "normalized_prediction and normalized_target must both be provided or both None."
            )
        if pred_np.size == 0:
            if normalized_prediction is not None:
                npred = _as_float64_numpy(normalized_prediction)
                nref = _as_float64_numpy(normalized_target)
                if npred.shape != nref.shape or npred.size != 0:
                    raise ValueError(
                        "Empty physical batch must pair with empty normalized tensors of matching shape."
                    )
            return
        if not np.isfinite(pred_np).all() or not np.isfinite(ref_np).all():
            raise ValueError("prediction and target must contain only finite values.")

        pred_c = self._to_channel_second(
            pred_np, name="prediction", channel_axis=self.channel_axis
        )
        ref_c = self._to_channel_second(
            ref_np, name="target", channel_axis=self.channel_axis
        )

        has_norm = normalized_prediction is not None
        if self._has_normalized is not None and self._has_normalized != has_norm:
            raise ValueError(
                "Cannot mix update() calls with and without normalized tensors "
                "on the same StreamingMultiFieldMetrics accumulator."
            )

        norm_case_delta = 0.0
        norm_field_delta: np.ndarray | None = None
        norm_batch_size = 0
        if has_norm:
            npred = _as_float64_numpy(normalized_prediction)
            nref = _as_float64_numpy(normalized_target)
            if npred.shape != nref.shape:
                raise ValueError(
                    "normalized_prediction and normalized_target must have identical shapes; "
                    f"received {npred.shape} and {nref.shape}."
                )
            if npred.size == 0:
                raise ValueError("normalized tensors cannot be empty for a non-empty physical batch.")
            if not np.isfinite(npred).all() or not np.isfinite(nref).all():
                raise ValueError("normalized tensors must contain only finite values.")
            norm_axis = (
                self.channel_axis
                if normalized_channel_axis is None
                else int(normalized_channel_axis)
            )
            npred_c = self._to_channel_second(
                npred, name="normalized_prediction", channel_axis=norm_axis
            )
            nref_c = self._to_channel_second(
                nref, name="normalized_target", channel_axis=norm_axis
            )
            if npred_c.shape != pred_c.shape:
                raise ValueError(
                    "Normalized and physical tensors must match in batch, channel, and spatial "
                    f"shapes after channel alignment; received {npred_c.shape} and {pred_c.shape}."
                )
            norm_batch_size = npred_c.shape[0]
            # Per-case overall normalized relative L2 (matching relative_l2_loss(reduction="none", eps=...))
            nerr_flat = (npred_c - nref_c).reshape(norm_batch_size, -1)
            nref_flat = nref_c.reshape(norm_batch_size, -1)
            case_err = np.linalg.norm(nerr_flat, axis=1)
            case_ref = np.maximum(np.linalg.norm(nref_flat, axis=1), self.eps)
            norm_case_delta = float(np.sum(case_err / case_ref))
            # Per-case per-field normalized relative L2
            nerr_f = (npred_c - nref_c).reshape(norm_batch_size, len(self.labels), -1)
            nref_f = nref_c.reshape(norm_batch_size, len(self.labels), -1)
            field_err = np.linalg.norm(nerr_f, axis=2)
            field_ref = np.maximum(np.linalg.norm(nref_f, axis=2), self.eps)
            norm_field_delta = np.sum(field_err / field_ref, axis=0)

        # Compute physical deltas before committing any accumulator state atomically.
        err_c = pred_c - ref_c
        reduce_axes = tuple(ax for ax in range(err_c.ndim) if ax != 1)
        elements_per_field = err_c.size // len(self.labels)
        field_sq_err_delta = np.sum(err_c * err_c, axis=reduce_axes)
        field_ref_sq_delta = np.sum(ref_c * ref_c, axis=reduce_axes)
        field_max_abs_delta = np.max(np.abs(err_c), axis=reduce_axes)

        self._pooled.update(pred_np, ref_np)
        self._field_count += elements_per_field
        self._field_sq_err += field_sq_err_delta
        self._field_ref_sq += field_ref_sq_delta
        self._field_max_abs = np.maximum(self._field_max_abs, field_max_abs_delta)
        self._has_normalized = has_norm
        if norm_field_delta is not None:
            self._norm_case_sum += norm_case_delta
            self._norm_field_sum += norm_field_delta
            self._norm_case_count += norm_batch_size

    def merge(self, other: StreamingMultiFieldMetrics) -> None:
        if other.labels != self.labels or other.eps != self.eps:
            raise ValueError(
                "Cannot merge StreamingMultiFieldMetrics with incompatible configuration."
            )
        if other._pooled.count == 0:
            return
        if (
            self._has_normalized is not None
            and other._has_normalized is not None
            and self._has_normalized != other._has_normalized
        ):
            raise ValueError(
                "Cannot merge accumulators with mismatched normalized-metric tracking."
            )
        self._pooled.merge(other._pooled)
        self._field_count += other._field_count
        self._field_sq_err += other._field_sq_err
        self._field_ref_sq += other._field_ref_sq
        self._field_max_abs = np.maximum(self._field_max_abs, other._field_max_abs)
        if other._has_normalized is not None:
            self._has_normalized = other._has_normalized
        self._norm_case_sum += other._norm_case_sum
        self._norm_field_sum += other._norm_field_sum
        self._norm_case_count += other._norm_case_count

    def compute(self) -> dict[str, float]:
        if self._pooled.count == 0:
            raise RuntimeError("No observations have been accumulated.")
        scores = self._pooled.compute()
        scores["pooled_physical_relative_l2"] = scores["relative_l2"]
        for idx, label in enumerate(self.labels):
            scores[f"{label}/rmse"] = math.sqrt(
                float(self._field_sq_err[idx]) / int(self._field_count[idx])
            )
            scores[f"{label}/relative_l2"] = math.sqrt(
                float(self._field_sq_err[idx])
                / max(float(self._field_ref_sq[idx]), 1.0e-30)
            )
            scores[f"{label}/max_absolute_error"] = float(self._field_max_abs[idx])
        if self._norm_case_count > 0:
            scores["normalized_relative_l2"] = self._norm_case_sum / self._norm_case_count
            for idx, label in enumerate(self.labels):
                scores[f"normalized_relative_l2_{label}"] = (
                    float(self._norm_field_sum[idx]) / self._norm_case_count
                )
        return scores


@dataclass(slots=True)
class TimingRecorder:
    """Collect elapsed times under explicit stage names."""

    timings: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        if not name:
            raise ValueError("timing name must be non-empty.")
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = self.timings.get(name, 0.0) + (
                time.perf_counter() - start
            )

    def add(self, name: str, seconds: float) -> None:
        if seconds < 0 or not math.isfinite(seconds):
            raise ValueError("elapsed time must be finite and non-negative.")
        self.timings[name] = self.timings.get(name, 0.0) + seconds
