"""Reusable trainers for DeepONet and Fourier neural operator families."""

from __future__ import annotations

import inspect
import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from chem_operator._models.deeponet import (
    CoordinateScaler,
    DeepONetTrainingConfig,
    _network,
    _PODOnlyDeepONet,
    _with_output_channel,
    deeponet_parameter_counts,
    make_deeponet_dataloader,
)
from chem_operator._models.pod import PODTransform
from chem_operator._models.training import train_deeponet_lazy

from .device import ForwardTimer, resolve_device, seed_worker
from .metrics import History, MetricEvent, StreamingRegressionMetrics
from .types import RunContext, TrainingOutcome

Reporter = Callable[[Mapping[str, float | int]], None]
BatchAdapter = Callable[
    [Any, torch.device, torch.dtype],
    tuple[Any, Any, Mapping[str, Any]],
]
LossFunction = Callable[[Any, Any, Mapping[str, Any]], torch.Tensor]
MetricAdapter = Callable[
    [Any, Any, Mapping[str, Any]],
    tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray],
]
BatchSize = Callable[[Any, Mapping[str, Any]], int]


def validate_positive_batch_size(value: Any, name: str = "batch_size") -> int:
    """Validate a positive non-boolean integer batch size."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer, got {type(value).__name__}.")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive.")
    return result


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters without making model-family assumptions."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def _atomic_torch_save(payload: Mapping[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=destination.suffix or ".pt",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().to(device="cpu").clone()
        for name, value in model.state_dict().items()
        if name != "_metadata"  # NeuralOperator reconstructs callable metadata from config.
    }


def _move_operator_model(model: torch.nn.Module, device, dtype) -> torch.nn.Module:
    """Match execution precision without discarding Fourier weights' imaginary parts."""
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    return model._apply(lambda value: value.to(
        device=device,
        dtype=complex_dtype if value.is_complex() else dtype if value.is_floating_point() else value.dtype,
    ))


def _verify_state_dict(
    expected: Mapping[str, torch.Tensor],
    actual: Mapping[str, torch.Tensor],
) -> None:
    actual = {name: value for name, value in actual.items() if name != "_metadata"}
    if expected.keys() != actual.keys():
        raise RuntimeError("Reloaded checkpoint has different state-dict keys.")
    for name in expected:
        if not torch.equal(expected[name].cpu(), actual[name].detach().cpu()):
            raise RuntimeError(f"Reloaded checkpoint tensor {name!r} differs.")


def _resolve_num_workers(explicit: int | None, context: RunContext) -> int:
    """Use a trainer's explicit worker count, else the run's ``--num-workers``."""
    if explicit is not None:
        return int(explicit)
    return int(getattr(context, "num_workers", 0))


class DeepONetTrainer:
    """DeepONet epoch loop, early stopping, checkpointing, and prediction.

    The trained objective is ``config.loss`` on the normalized targets, named
    :attr:`loss_term` (``normalized_relative_l2_loss`` or ``normalized_mse_loss``);
    the kept checkpoint is the epoch with its lowest validation value. Every
    epoch reports ``train_``, ``valid_`` and ``best_valid_<loss_term>`` (the
    running minimum), plus ``valid_normalized_relative_l2`` and
    ``best_valid_normalized_relative_l2`` (its value at the kept epoch): the
    mean per-case relative L2 on the normalized targets, which
    :func:`evaluate_deeponet` reports as ``normalized_relative_l2`` (the norm
    clamp here is the dtype epsilon instead of 1e-8, which matters only for
    near-zero targets). History records it as ``normalized_relative_l2``, the
    name every operator uses, so DeepONets tune and plot like the others.
    """

    CHECKPOINT_VERSION = 1

    def __init__(
        self,
        config: DeepONetTrainingConfig,
        *,
        coordinate_scaler: CoordinateScaler | None = None,
        pod: PODTransform | None = None,
        target_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        early_stopping_patience: int | None = None,
        num_workers: int | None = None,
        pin_memory: bool = False,
        reporter: Reporter | None = None,
        checkpoint_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.coordinate_scaler = coordinate_scaler
        self.pod = pod
        self.target_transform = target_transform
        self.early_stopping_patience = early_stopping_patience
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.reporter = reporter
        self.checkpoint_metadata = dict(checkpoint_metadata or {})
        self.model: torch.nn.Module | None = None
        self._architecture: dict[str, int] | None = None
        self._history: tuple[MetricEvent, ...] = ()

    @property
    def loss_term(self) -> str:
        """Name of the trained objective: ``normalized_<config.loss>_loss``."""
        return f"normalized_{self.config.loss}_loss"

    @property
    def checkpoint_metric(self) -> str:
        """The validation metric that picks the kept epoch: the trained :attr:`loss_term`."""
        return self.loss_term

    def reported_metrics(self) -> frozenset[str]:
        """Metric names in every epoch's report, any of which can be the tuning metric."""
        term = self.loss_term
        return frozenset({
            f"train_{term}",
            f"valid_{term}",
            f"best_valid_{term}",
            "valid_normalized_relative_l2",
            "best_valid_normalized_relative_l2",
        })

    def fit(
        self,
        train: Any,
        validation: Any,
        context: RunContext,
    ) -> TrainingOutcome:
        device = resolve_device(context.device)
        seed_worker(context.seed)
        if self.config.seed != context.seed:
            raise ValueError(
                "DeepONetTrainingConfig.seed must match RunContext.seed."
            )
        if self.coordinate_scaler is None:
            first = train[0]
            self.coordinate_scaler = CoordinateScaler.fit(
                _numpy(first["trunk"])
            )
        sample = train[0]
        sample_target = sample["target"]
        transform = self.target_transform
        if self.pod is not None:
            transform = self.pod.flatten_tensor
        if transform is not None:
            sample_target = transform(sample_target)
        self._architecture = {
            "branch_width": int(sample["branch"].shape[-1]),
            "trunk_width": int(sample["trunk"].shape[-1]),
            "output_width": int(sample_target.shape[-1]),
        }

        history = History()
        term = self.loss_term
        # train_deeponet_lazy's generic names, renamed for the report.
        report_names = {
            "train_loss": f"train_{term}",
            "valid_loss": f"valid_{term}",
            "best_valid_loss": f"best_valid_{term}",
            "valid_relative_l2": "valid_normalized_relative_l2",
        }
        best_normalized = float("inf")

        def record(metrics: Mapping[str, float | int]) -> None:
            nonlocal best_normalized
            if metrics["is_best"]:
                best_normalized = float(metrics["valid_relative_l2"])
            epoch = int(metrics["epoch"])
            history.record(epoch, "train", "objective", float(metrics["train_loss"]))
            history.record(epoch, "val", "objective", float(metrics["valid_loss"]))
            history.record(
                epoch,
                "val",
                "normalized_relative_l2",
                float(metrics["valid_relative_l2"]),
            )
            history.record(
                epoch, "train", "elapsed_seconds", float(metrics["elapsed_seconds"])
            )
            if self.reporter is not None:
                report = {report_names.get(key, key): value for key, value in metrics.items()}
                report["best_valid_normalized_relative_l2"] = best_normalized
                self.reporter(report)

        started = time.perf_counter()
        model, legacy_history = train_deeponet_lazy(
            train,
            validation,
            config=self.config,
            coordinate_scaler=self.coordinate_scaler,
            target_transform=self.target_transform,
            pod=self.pod,
            reporter=record,
            early_stopping_patience=self.early_stopping_patience,
            num_workers=_resolve_num_workers(self.num_workers, context),
            pin_memory=self.pin_memory,
            device=device,
            dtype=context.dtype,
        )
        elapsed = time.perf_counter() - started
        self.model = model
        self._history = history.events
        checkpoint = self.save_checkpoint(context.paths.checkpoint(".pt"))
        expected = _cpu_state_dict(model)
        reloaded = self._model_from_payload(
            torch.load(checkpoint, map_location="cpu", weights_only=True),
            device=device,
            dtype=context.dtype,
        )
        _verify_state_dict(expected, reloaded.state_dict())
        self.model = reloaded.eval()
        best_epoch = legacy_history.best_epoch
        if best_epoch is None:
            raise RuntimeError("DeepONet training did not select a best epoch.")
        validation_normalized = next(
            event.value
            for event in reversed(self._history)
            if event.epoch == best_epoch
            and event.split == "val"
            and event.metric == "normalized_relative_l2"
        )
        return TrainingOutcome(
            history=self._history,
            best_epoch=best_epoch,
            timings={"final_training_seconds": elapsed},
            checkpoint=checkpoint,
            metadata={
                **deeponet_parameter_counts(self.model),
                "config": asdict(self.config),
                "checkpoint_metric": self.checkpoint_metric,
                "checkpoint_reload_verified": True,
            },
            metrics={
                f"validation_{term}": legacy_history.best_valid_loss,
                "validation_normalized_relative_l2": validation_normalized,
            },
        )

    def predict(
        self,
        data: Any,
        context: RunContext,
        *,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        if self.model is None or self.coordinate_scaler is None:
            raise RuntimeError("Fit or load a DeepONet checkpoint before prediction.")
        effective_batch_size = (
            self.config.batch_size if batch_size is None else validate_positive_batch_size(batch_size)
        )
        if effective_batch_size < 1:
            raise ValueError("batch_size must be positive.")
        device = resolve_device(context.device)
        self.model.to(device=device, dtype=context.dtype).eval()
        loader = make_deeponet_dataloader(
            data,
            batch_size=effective_batch_size,
            shuffle=False,
            coordinate_scaler=self.coordinate_scaler,
            target_transform=self.target_transform,
            num_workers=_resolve_num_workers(self.num_workers, context),
            pin_memory=self.pin_memory,
            seed=context.seed,
        )
        predictions: list[torch.Tensor] = []
        forward_timer = ForwardTimer(device)
        # DeepXDE can select CUDA as PyTorch's default device on import.
        # DataLoader sampling uses a CPU generator; keep its allocations on
        # CPU and move model inputs to the requested device explicitly below.
        with torch.device("cpu"), torch.no_grad():
            for batch in loader:
                branch = batch["branch"].to(device=device, dtype=context.dtype)
                trunk = batch["trunk"].to(device=device, dtype=context.dtype)
                prediction = forward_timer(self.model, (branch, trunk))
                if self.pod is not None:
                    prediction = self.pod.unflatten_tensor(prediction)
                else:
                    prediction = _with_output_channel(
                        prediction,
                        int(batch["target"].shape[-1]),
                    )
                predictions.append(prediction.detach().cpu())
        if not predictions:
            raise RuntimeError("Prediction loader produced no batches.")
        self._last_predict_forward_seconds = forward_timer.seconds
        return torch.cat(predictions)

    def resolved_config(self) -> dict[str, Any]:
        """Return the training configuration as a JSON-compatible mapping."""
        return self.config.to_dict()

    def save_checkpoint(self, path: str | Path) -> Path:
        if self.model is None or self.coordinate_scaler is None or self._architecture is None:
            raise RuntimeError("Fit or load a DeepONet before saving a checkpoint.")
        payload = {
            "checkpoint_version": self.CHECKPOINT_VERSION,
            "trainer": "deeponet",
            "config": asdict(self.config),
            "architecture": self._architecture,
            "coordinate_scaler": {
                "minimum": torch.as_tensor(self.coordinate_scaler.minimum),
                "span": torch.as_tensor(self.coordinate_scaler.span),
            },
            "pod": self.pod.state_dict() if self.pod is not None else None,
            "metadata": self.checkpoint_metadata,
            "state_dict": _cpu_state_dict(self.model),
        }
        return _atomic_torch_save(payload, path)

    def load_checkpoint(self, path: str | Path, context: RunContext) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.config = DeepONetTrainingConfig.from_dict(payload["config"])
        scaler = payload["coordinate_scaler"]
        self.coordinate_scaler = CoordinateScaler(
            minimum=_numpy(scaler["minimum"]),
            span=_numpy(scaler["span"]),
        )
        state = payload.get("pod")
        self.pod = PODTransform.from_state_dict(state) if state is not None else None
        self.checkpoint_metadata = dict(payload.get("metadata", {}))
        self._architecture = {
            name: int(value) for name, value in payload["architecture"].items()
        }
        self.model = self._model_from_payload(
            payload,
            device=resolve_device(context.device),
            dtype=context.dtype,
        ).eval()

    @staticmethod
    def _model_from_payload(
        payload: Mapping[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.nn.Module:
        if payload.get("checkpoint_version") != DeepONetTrainer.CHECKPOINT_VERSION:
            raise ValueError("Unsupported DeepONet checkpoint version.")
        config = DeepONetTrainingConfig.from_dict(payload["config"])
        architecture = payload["architecture"]
        state = payload.get("pod")
        pod = PODTransform.from_state_dict(state) if state is not None else None
        if pod is None:
            model = _network(
                int(architecture["branch_width"]),
                int(architecture["trunk_width"]),
                int(architecture["output_width"]),
                config,
            )
        else:
            model = _PODOnlyDeepONet(int(architecture["branch_width"]), pod, config)
        model = model.to(device=device, dtype=dtype)
        model.load_state_dict(payload["state_dict"], strict=True)
        return model


def _numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


@dataclass(frozen=True, slots=True)
class LossTerm:
    """One named, weighted component of a composite FNO objective.

    ``physics=True`` marks a PDE/constraint residual that an
    :class:`OperatorTrainer` may skip during validation (tuning trials).
    """

    name: str
    function: LossFunction
    weight: float = 1.0
    physics: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("loss term name must be non-empty.")
        if self.weight < 0 or not np.isfinite(self.weight):
            raise ValueError("loss term weight must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class ValidationHook:
    """Extra validation metrics an :class:`OperatorTrainer` computes after each epoch.

    ``compute(model, device, dtype)`` runs on the model in eval mode without
    gradients and returns exactly ``names``. The values join the epoch's
    validation metrics, so they are recorded, reported as ``valid_``/``best_valid_``
    and can be the checkpoint or tuning metric. Use it for scores the one-batch
    validation loop cannot compute, such as recursive rollouts.
    """

    names: tuple[str, ...]
    compute: Callable[[torch.nn.Module, torch.device, torch.dtype], Mapping[str, float]]

    def __post_init__(self) -> None:
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("validation hook names must be non-empty and unique.")


def mse_loss_term(
    prediction: torch.Tensor,
    target: torch.Tensor,
    batch: Mapping[str, Any],
) -> torch.Tensor:
    del batch
    return torch.nn.functional.mse_loss(prediction, target)


def default_fno_batch_adapter(
    batch: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Any, torch.Tensor, Mapping[str, Any]]:
    """Adapt the standard ``FNOAdapter`` mapping to trainer inputs."""
    if not isinstance(batch, Mapping) or "x" not in batch or "y" not in batch:
        raise TypeError("Default FNO batches must be mappings containing x and y.")
    inputs = batch["x"].to(device=device, dtype=dtype)
    target = batch["y"].to(device=device, dtype=dtype)
    moved = {
        name: (
            value.to(device=device, dtype=dtype)
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value.to(device=device)
            if isinstance(value, torch.Tensor)
            else value
        )
        for name, value in batch.items()
    }
    return inputs, target, moved


def default_metric_adapter(
    prediction: Any,
    target: Any,
    batch: Mapping[str, Any],
) -> tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray]:
    """Select tensor predictions and targets for shared regression metrics."""
    del batch
    if not isinstance(prediction, (torch.Tensor, np.ndarray)) or not isinstance(
        target, (torch.Tensor, np.ndarray)
    ):
        raise TypeError(
            "Non-tensor outputs require an explicit metric_adapter that returns "
            "physical prediction and target tensors."
        )
    return prediction, target


def default_batch_size(target: Any, batch: Mapping[str, Any]) -> int:
    """Infer a batch dimension from the first tensor-like target value."""
    del batch
    leaf = _first_tensor(target)
    if leaf.ndim == 0:
        raise ValueError("A target tensor must include a batch dimension.")
    return int(leaf.shape[0])


def _first_tensor(value: Any) -> torch.Tensor | np.ndarray:
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return value
    if isinstance(value, Mapping):
        for item in value.values():
            try:
                return _first_tensor(item)
            except TypeError:
                continue
    elif isinstance(value, (tuple, list)):
        for item in value:
            try:
                return _first_tensor(item)
            except TypeError:
                continue
    raise TypeError("No tensor-like value was found.")


def _call_model(model: torch.nn.Module, inputs: Any) -> Any:
    if isinstance(inputs, tuple):
        return model(*inputs)
    if isinstance(inputs, Mapping):
        return model(**inputs)
    return model(inputs)


def _detach_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {name: _detach_cpu(item) for name, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_detach_cpu(item) for item in value)
    if isinstance(value, list):
        return [_detach_cpu(item) for item in value]
    raise TypeError(
        "FNO predictions must be tensors or nested mappings/sequences of tensors."
    )


def _concatenate_batches(values: Sequence[Any]) -> Any:
    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(values)
    if isinstance(first, Mapping):
        keys = tuple(first)
        if any(tuple(value) != keys for value in values):
            raise ValueError("Prediction mappings have inconsistent keys.")
        return {
            name: _concatenate_batches([value[name] for value in values])
            for name in keys
        }
    if isinstance(first, tuple):
        if any(len(value) != len(first) for value in values):
            raise ValueError("Prediction tuples have inconsistent lengths.")
        return tuple(
            _concatenate_batches([value[index] for value in values])
            for index in range(len(first))
        )
    if isinstance(first, list):
        if any(len(value) != len(first) for value in values):
            raise ValueError("Prediction lists have inconsistent lengths.")
        return [
            _concatenate_batches([value[index] for value in values])
            for index in range(len(first))
        ]
    raise TypeError(f"Cannot concatenate prediction type {type(first).__name__}.")


class OperatorTrainer:
    """Model-factory-driven operator trainer with optional composite losses.

    ``forward_adapter`` can compute model-dependent residuals once per batch
    and attach them to the adapted batch for named loss terms. Autodiff PDEs
    opt into ``validation_requires_grad``; prediction stays gradient-free.

    ``validation_physics=False`` skips ``LossTerm(physics=True)`` terms in
    validation passes (the Tuner sets it inside trials). Forward adapters that
    accept a ``compute_physics`` keyword are told whether to build residuals.

    Validation metrics are ``objective`` (the weighted sum of the loss terms),
    each loss term by name, the physical-unit
    :attr:`StreamingRegressionMetrics.NAMES`, and the names of an optional
    :class:`ValidationHook`, run once per epoch during :meth:`fit` only.
    ``checkpoint_metric`` names the one that picks the kept epoch (lowest value
    wins). Every epoch reports ``valid_<name>`` and ``best_valid_<name>`` for
    each of them, where
    ``best_valid_<name>`` is the value at the kept epoch so far; a tuner can
    rank trials on any of these (see :meth:`reported_metrics`).
    """

    CHECKPOINT_VERSION = 1

    def __init__(  # pylint: disable=too-many-arguments
        self,
        model_factory: Callable[[Mapping[str, Any]], torch.nn.Module],
        config: Mapping[str, Any],
        *,
        loss_terms: Sequence[LossTerm] | None = None,
        batch_adapter: BatchAdapter = default_fno_batch_adapter,
        prediction_transform: Callable[[Any], Any] | None = None,
        target_transform: Callable[[Any], Any] | None = None,
        metric_adapter: MetricAdapter = default_metric_adapter,
        batch_size: BatchSize = default_batch_size,
        checkpoint_metric: str = "relative_l2",
        early_stopping_patience: int | None = None,
        num_workers: int | None = None,
        pin_memory: bool = False,
        reporter: Reporter | None = None,
        checkpoint_metadata: Mapping[str, Any] | None = None,
        forward_adapter: Callable[[torch.nn.Module, Any, Mapping[str, Any]], Any] | None = None,
        validation_requires_grad: bool = False,
        validation_physics: bool = True,
        validation_hook: ValidationHook | None = None,
    ) -> None:
        self.validation_hook = validation_hook
        self.forward_adapter = forward_adapter
        self._adapter_takes_physics = (
            forward_adapter is not None
            and accepts_keyword(forward_adapter, "compute_physics")
        )
        self.validation_requires_grad = validation_requires_grad
        self.validation_physics = validation_physics
        self.model_factory = model_factory
        self.config = dict(config)
        self.loss_terms = tuple(loss_terms or (LossTerm("mse_loss", mse_loss_term),))
        if not self.loss_terms:
            raise ValueError("OperatorTrainer requires at least one loss term.")
        if early_stopping_patience is not None and early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive.")
        if num_workers is not None and num_workers < 0:
            raise ValueError("num_workers cannot be negative.")
        self.batch_adapter = batch_adapter
        self.prediction_transform = prediction_transform
        self.target_transform = target_transform
        self.metric_adapter = metric_adapter
        self.batch_size = batch_size
        if checkpoint_metric not in self.validation_metric_names():
            raise ValueError(
                f"checkpoint_metric {checkpoint_metric!r} is not a validation metric; "
                f"choose one of {', '.join(self.validation_metric_names())}."
            )
        self.checkpoint_metric = checkpoint_metric
        self.early_stopping_patience = early_stopping_patience
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.reporter = reporter
        self.checkpoint_metadata = dict(checkpoint_metadata or {})
        self.model: torch.nn.Module | None = None
        self._history: tuple[MetricEvent, ...] = ()

    def fit(  # pylint: disable=too-many-locals
        self,
        train: Any,
        validation: Any,
        context: RunContext,
    ) -> TrainingOutcome:
        epochs = int(self.config.get("epochs", 0))
        batch_size = int(self.config.get("batch_size", 0))
        if epochs < 1 or batch_size < 1:
            raise ValueError("FNO config requires positive epochs and batch_size.")
        device = resolve_device(context.device)
        seed_worker(context.seed)
        model = _move_operator_model(self.model_factory(self.config), device, context.dtype)
        self.model = model
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(self.config["learning_rate"]),
            weight_decay=float(self.config.get("weight_decay", 0.0)),
        )
        train_loader = self._loader(
            train,
            batch_size=batch_size,
            shuffle=True,
            seed=context.seed,
            context=context,
        )
        validation_loader = self._loader(
            validation,
            batch_size=batch_size,
            shuffle=False,
            seed=context.seed,
            context=context,
        )
        history = History()
        best_metric = float("inf")
        best_epoch = 0
        # Every validation metric at the kept epoch, reported as best_valid_<name>.
        best_validation: dict[str, float] = {}
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        started = time.perf_counter()
        for epoch in range(1, epochs + 1):
            train_metrics = self._epoch(
                train_loader,
                device=device,
                dtype=context.dtype,
                optimizer=optimizer,
            )
            validation_metrics = self._epoch(
                validation_loader,
                device=device,
                dtype=context.dtype,
                optimizer=None,
                physics=self.validation_physics,
            )
            if self.validation_hook is not None:
                validation_metrics.update(self._run_validation_hook(device, context.dtype))
            # Cumulative training-loop wall clock; per-batch float() calls sync CUDA.
            elapsed_seconds = time.perf_counter() - started
            history.record(epoch, "train", "elapsed_seconds", elapsed_seconds)
            for name, value in train_metrics.items():
                history.record(epoch, "train", name, value)
            for name, value in validation_metrics.items():
                history.record(epoch, "val", name, value)
            if self.checkpoint_metric not in validation_metrics:
                raise KeyError(
                    f"Validation metrics do not contain checkpoint metric "
                    f"{self.checkpoint_metric!r}."
                )
            selected = validation_metrics[self.checkpoint_metric]
            is_best = selected < best_metric
            if is_best:
                best_metric = selected
                best_epoch = epoch
                best_validation = dict(validation_metrics)
                best_state = _cpu_state_dict(model)
                stale_epochs = 0
            else:
                stale_epochs += 1
            report = {
                "epoch": epoch,
                "elapsed_seconds": elapsed_seconds,
                "train_objective": train_metrics["objective"],
                **{f"valid_{name}": value for name, value in validation_metrics.items()},
                **{
                    f"best_valid_{name}": best_validation.get(name, float("inf"))
                    for name in validation_metrics
                },
                "best_epoch": best_epoch,
                "is_best": int(is_best),
                "n_params": count_parameters(model),
            }
            if self.reporter is not None:
                self.reporter(report)
            if (
                self.early_stopping_patience is not None
                and stale_epochs >= self.early_stopping_patience
            ):
                break
        elapsed = time.perf_counter() - started
        if best_state is None:
            raise RuntimeError("FNO training did not produce a valid checkpoint.")
        model.load_state_dict(best_state, strict=True)
        model.eval()
        self._history = history.events
        checkpoint = self.save_checkpoint(context.paths.checkpoint(".pt"))
        reloaded = self._model_from_payload(
            torch.load(checkpoint, map_location="cpu", weights_only=True),
            device=device,
            dtype=context.dtype,
        )
        _verify_state_dict(best_state, reloaded.state_dict())
        self.model = reloaded.eval()
        return TrainingOutcome(
            history=self._history,
            best_epoch=best_epoch,
            timings={"final_training_seconds": elapsed},
            checkpoint=checkpoint,
            metadata={
                "n_params": count_parameters(self.model),
                "config": dict(self.config),
                "loss_terms": [term.name for term in self.loss_terms],
                "checkpoint_metric": self.checkpoint_metric,
                "checkpoint_reload_verified": True,
            },
            metrics={f"validation_{self.checkpoint_metric}": best_metric},
        )

    def validation_metric_names(self) -> tuple[str, ...]:
        """Names of the validation metrics: ``objective``, the loss terms, then the shared metrics.

        Physics terms are computed in validation only while ``validation_physics`` is on;
        the Tuner keeps it on whenever the tuning or checkpoint metric depends on them.
        """
        names = ["objective", *(term.name for term in self.loss_terms)]
        names.extend(name for name in StreamingRegressionMetrics.NAMES if name not in names)
        if self.validation_hook is not None:
            clashes = set(self.validation_hook.names) & set(names)
            if clashes:
                raise ValueError(f"validation hook names {sorted(clashes)} clash with other metrics.")
            names.extend(self.validation_hook.names)
        return tuple(names)

    def _run_validation_hook(self, device: torch.device, dtype: torch.dtype) -> dict[str, float]:
        """Run the :class:`ValidationHook` on the model in eval mode, without gradients."""
        assert self.validation_hook is not None and self.model is not None
        self.model.eval()
        with torch.no_grad():
            values = dict(self.validation_hook.compute(self.model, device, dtype))
        if set(values) != set(self.validation_hook.names):
            raise KeyError(
                f"Validation hook returned {sorted(values)}; "
                f"expected {sorted(self.validation_hook.names)}."
            )
        return {name: float(values[name]) for name in self.validation_hook.names}

    def reported_metrics(self) -> frozenset[str]:
        """Metric names in every epoch's report, any of which can be the tuning metric."""
        names = self.validation_metric_names()
        return frozenset(
            {
                "train_objective",
                *(f"valid_{name}" for name in names),
                *(f"best_valid_{name}" for name in names),
            }
        )

    def metric_needs_validation_physics(self, metric: str) -> bool:
        """Whether ``metric`` or the checkpoint metric depends on physics terms.

        A metric depends on physics when it names a ``physics=True`` term or is
        ``objective`` while any physics term has a positive weight.
        """
        physics = [term for term in self.loss_terms if term.physics]
        names = {term.name for term in physics}
        if any(term.weight > 0 for term in physics):
            names.add("objective")
        return any(
            _strip_validation_prefix(candidate) in names
            for candidate in (metric, self.checkpoint_metric)
        )

    def evaluate_losses(self, data: Any, context: RunContext) -> dict[str, float]:
        """Evaluate named objectives and shared metrics, including PDE residuals."""
        return self._epoch(
            self._loader(data, batch_size=int(self.config["batch_size"]),
                         shuffle=False, seed=context.seed, context=context),
            device=resolve_device(context.device), dtype=context.dtype, optimizer=None,
        )

    def _epoch(
        self,
        loader: DataLoader,
        *,
        device: torch.device,
        dtype: torch.dtype,
        optimizer: torch.optim.Optimizer | None,
        physics: bool = True,
    ) -> dict[str, float]:
        if self.model is None:
            raise RuntimeError("FNO model has not been constructed.")
        training = optimizer is not None
        self.model.train(training)
        compute_physics = training or physics
        terms = tuple(
            term for term in self.loss_terms if compute_physics or not term.physics
        )
        totals = {term.name: 0.0 for term in terms}
        objective_total = 0.0
        samples = 0
        shared = StreamingRegressionMetrics()
        gradient_context = (
            torch.enable_grad()
            if training or (self.validation_requires_grad and compute_physics)
            else torch.no_grad()
        )
        with gradient_context:
            for raw_batch in loader:
                inputs, target, batch = self.batch_adapter(raw_batch, device, dtype)
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                if self.forward_adapter is None:
                    prediction = _call_model(self.model, inputs)
                elif self._adapter_takes_physics:
                    prediction = self.forward_adapter(
                        self.model, inputs, batch, compute_physics=compute_physics
                    )
                else:
                    prediction = self.forward_adapter(self.model, inputs, batch)
                count = self.batch_size(target, batch)
                objective = _first_tensor(prediction).new_zeros(())
                for term in terms:
                    value = term.function(prediction, target, batch)
                    if value.ndim != 0:
                        value = value.mean()
                    objective = objective + term.weight * value
                    totals[term.name] += float(value.detach()) * count
                if optimizer is not None:
                    objective.backward()
                    optimizer.step()
                objective_total += float(objective.detach()) * count
                samples += count
                metric_prediction = (
                    prediction
                    if self.prediction_transform is None
                    else self.prediction_transform(prediction)
                )
                metric_target = (
                    target
                    if self.target_transform is None
                    else self.target_transform(target)
                )
                metric_prediction, metric_target = self.metric_adapter(
                    metric_prediction,
                    metric_target,
                    batch,
                )
                shared.update(metric_prediction, metric_target)
        if samples == 0:
            raise RuntimeError("FNO DataLoader produced no samples.")
        return {
            "objective": objective_total / samples,
            **{name: value / samples for name, value in totals.items()},
            **shared.compute(),
        }

    def _loader(
        self,
        data: Any,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int,
        context: RunContext | None = None,
    ) -> DataLoader:
        if isinstance(data, DataLoader):
            return data
        workers = (
            _resolve_num_workers(self.num_workers, context)
            if context is not None
            else int(self.num_workers or 0)
        )
        return DataLoader(
            data,
            batch_size=min(batch_size, len(data)),
            shuffle=shuffle,
            num_workers=workers,
            persistent_workers=workers > 0,
            pin_memory=self.pin_memory,
            generator=torch.Generator(device="cpu").manual_seed(seed),
        )

    def predict(
        self,
        data: Any,
        context: RunContext,
        *,
        batch_size: int | None = None,
    ) -> Any:
        if self.model is None:
            raise RuntimeError("Fit or load an FNO checkpoint before prediction.")
        effective_batch_size = (
            int(self.config["batch_size"]) if batch_size is None else validate_positive_batch_size(batch_size)
        )
        if effective_batch_size < 1:
            raise ValueError("batch_size must be positive.")
        device = resolve_device(context.device)
        _move_operator_model(self.model, device, context.dtype).eval()
        loader = self._loader(
            data,
            batch_size=effective_batch_size,
            shuffle=False,
            seed=context.seed,
            context=context,
        )
        predictions: list[Any] = []
        forward_timer = ForwardTimer(device)
        with torch.no_grad():
            for raw_batch in loader:
                inputs, _, _ = self.batch_adapter(raw_batch, device, context.dtype)
                output = forward_timer(_call_model, self.model, inputs)
                predictions.append(_detach_cpu(output))
        if not predictions:
            raise RuntimeError("Prediction loader produced no batches.")
        self._last_predict_forward_seconds = forward_timer.seconds
        return _concatenate_batches(predictions)

    def resolved_config(self) -> dict[str, Any]:
        """Return a copy of the hyperparameter mapping the model is built and trained from."""
        return dict(self.config)

    def save_checkpoint(self, path: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError("Fit or load an FNO before saving a checkpoint.")
        return _atomic_torch_save(
            {
                "checkpoint_version": self.CHECKPOINT_VERSION,
                "trainer": "fno",
                "config": dict(self.config),
                "metadata": self.checkpoint_metadata,
                "state_dict": _cpu_state_dict(self.model),
            },
            path,
        )

    def load_checkpoint(self, path: str | Path, context: RunContext) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.config = dict(payload["config"])
        self.checkpoint_metadata = dict(payload.get("metadata", {}))
        self.model = self._model_from_payload(
            payload,
            device=resolve_device(context.device),
            dtype=context.dtype,
        ).eval()

    def _model_from_payload(
        self,
        payload: Mapping[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.nn.Module:
        if payload.get("checkpoint_version") != self.CHECKPOINT_VERSION:
            raise ValueError("Unsupported FNO checkpoint version.")
        model = _move_operator_model(self.model_factory(payload["config"]), device, dtype)
        model.load_state_dict(payload["state_dict"], strict=True)
        return model

def accepts_keyword(function: Callable[..., Any], name: str) -> bool:
    """Return whether ``function`` accepts ``name`` as a keyword argument."""
    parameters = inspect.signature(function).parameters.values()
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        or parameter.name == name
        for parameter in parameters
    )


def accepts_context(factory: Callable[..., Any]) -> bool:
    """Return whether a trainer factory explicitly accepts a run context."""
    return accepts_keyword(factory, "context")


def _strip_validation_prefix(metric: str) -> str:
    """Map a reported metric (``best_valid_x``/``valid_x``) to its term name."""
    for prefix in ("best_valid_", "valid_"):
        if metric.startswith(prefix):
            return metric[len(prefix):]
    return metric
