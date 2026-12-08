"""One lifecycle for tuning, training, evaluation, and run artifacts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any

from .artifacts import ArtifactStore, build_manifest
from .comparison import config_differences, train_config_source_chain
from .tuning import Tuner, TuningOutcome
from .types import EvaluationOutcome, RunContext, Trainer, TrainingOutcome

Evaluator = Callable[[Trainer, Any, RunContext], EvaluationOutcome]


def source_tuning_seconds(train_config_source: str) -> float:
    """Return the tuning time behind hyperparameters loaded from another run.

    ``train_config_source`` is the label from ``resolve_train_config``. Only a
    run directory carries a tuning time; this run's own tuning (``tuning``,
    ``best``, ``best:<run>``) and JSON files give 0. A source that was itself
    trained from a saved configuration is followed back to the run that tuned.
    """
    for _, manifest in train_config_source_chain(train_config_source):
        seconds = float((manifest.get("timings") or {}).get("tuning_seconds") or 0.0)
        if seconds:
            return seconds
    return 0.0


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    """Scientific metadata shared by every model trained for one problem."""

    problem_id: str
    model_id: str
    benchmark_protocol_id: str
    dataset_fingerprints: Mapping[str, str | None]
    fields: Sequence[str]
    channels: Sequence[str] | Mapping[str, Sequence[str]]
    units: Mapping[str, str]
    coordinates: Sequence[str] | Mapping[str, Any]
    selected_test_case_ids: Sequence[str | int]
    tuning_budget: Mapping[str, Any] = field(default_factory=dict)
    project_root: str | Path | None = None

    def __post_init__(self) -> None:
        for name in ("problem_id", "model_id", "benchmark_protocol_id"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be non-empty.")
        if not {"train", "validation", "test"} <= set(
            self.dataset_fingerprints
        ):
            raise ValueError(
                "dataset_fingerprints must contain train, validation, and test."
            )
        if not self.fields:
            raise ValueError("fields must be non-empty.")
        object.__setattr__(self, "dataset_fingerprints", dict(self.dataset_fingerprints))
        object.__setattr__(self, "fields", tuple(self.fields))
        object.__setattr__(self, "units", dict(self.units))
        object.__setattr__(self, "selected_test_case_ids", tuple(self.selected_test_case_ids))
        object.__setattr__(self, "tuning_budget", dict(self.tuning_budget))


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """One trained and evaluated run. ``timings`` are the ones it is completed with."""

    context: RunContext
    training: TrainingOutcome
    evaluation: EvaluationOutcome
    timings: Mapping[str, float] = field(default_factory=dict)


def _merge_provenance(
    existing: Mapping[str, Any] | None,
    incoming: Mapping[str, Any] | None,
    *,
    requested_seeds: Sequence[int] | None = None,
    preserve_tuning: bool = False,
) -> dict[str, Any]:
    """Merge provenance when reopening an existing run directory across stages."""
    merged = dict(existing or {})
    new_vals = dict(incoming or {})
    prev_loading = merged.get("data_loading")
    new_loading = new_vals.get("data_loading")
    if prev_loading is not None and new_loading is not None and prev_loading != new_loading:
        merged.setdefault("tuning_data_loading", prev_loading)
    prev_seeds = merged.get("requested_seeds")
    new_seeds = new_vals.get("requested_seeds")
    tuning_keys = frozenset({"tune_seed", "tuning_resources"})
    for key, value in new_vals.items():
        if key == "requested_seeds":
            continue
        if preserve_tuning and key in tuning_keys and key in merged:
            continue
        merged[key] = value
    combined_seeds: list[int] = []
    for source in (prev_seeds, new_seeds, requested_seeds):
        if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
            for seed in source:
                seed_int = int(seed)
                if seed_int not in combined_seeds:
                    combined_seeds.append(seed_int)
    if combined_seeds:
        merged["requested_seeds"] = combined_seeds
    return merged


def _resolve_executed_epochs(training: TrainingOutcome) -> int:
    explicit = training.metadata.get("executed_epochs")
    if explicit is not None and not isinstance(explicit, bool):
        return int(explicit)
    positive = [int(event.epoch) for event in training.history if int(event.epoch) > 0]
    if positive:
        return max(positive)
    return len({int(event.epoch) for event in training.history})


class ExperimentRunner:
    """Own model-independent experiment lifecycle and artifact mechanics."""

    def __init__(self, context: RunContext, spec: ExperimentSpec) -> None:
        root = context.paths.root_run_dir
        if root.parent.name != spec.model_id:
            raise ValueError("RunContext model path and ExperimentSpec.model_id differ.")
        if root.parent.parent.name != spec.problem_id:
            raise ValueError("RunContext problem path and ExperimentSpec.problem_id differ.")
        self.context = context
        self.spec = spec
        self.artifacts = ArtifactStore(context)

    def start(
        self,
        *,
        parameter_count: int = 0,
        timings: Mapping[str, float | None] | None = None,
        allow_completed: bool = False,
    ) -> None:
        """Create the manifest or reopen an unfinished (or, if allowed, completed) run."""
        if self.artifacts.paths.manifest.is_file():
            manifest = self.artifacts.read_manifest()
            for name in ("problem_id", "model_id", "benchmark_protocol_id"):
                if manifest[name] != getattr(self.spec, name):
                    raise ValueError(f"Existing manifest has a different {name}.")
            for name in ("dataset_fingerprints", "fields", "channels", "units", "coordinates", "selected_test_case_ids"):
                expected = json.loads(json.dumps(getattr(self.spec, name)))
                if manifest[name] != expected:
                    raise ValueError(f"Existing manifest has a different {name}.")
            if manifest["status"] == "completed" and not allow_completed:
                raise FileExistsError(
                    f"Completed run already exists at {self.context.paths.run_dir}."
                )
            self.artifacts.update_manifest(status="running", failure=None)
            return
        self.artifacts.write_manifest(
            build_manifest(
                self.context,
                problem_id=self.spec.problem_id,
                model_id=self.spec.model_id,
                benchmark_protocol_id=self.spec.benchmark_protocol_id,
                dataset_fingerprints=self.spec.dataset_fingerprints,
                fields=self.spec.fields,
                channels=self.spec.channels,
                units=self.spec.units,
                coordinates=self.spec.coordinates,
                selected_test_case_ids=self.spec.selected_test_case_ids,
                parameter_count=parameter_count,
                tuning_budget=self.spec.tuning_budget,
                project_root=self.spec.project_root,
                timings=timings,
            )
        )

    def tune(
        self,
        tuner: Tuner,
        train: Any,
        validation: Any,
        **kwargs: Any,
    ) -> TuningOutcome:
        self.start()
        try:
            return tuner.fit(
                train,
                validation,
                self.context,
                artifact_store=self.artifacts,
                **kwargs,
            )
        except BaseException as error:
            self.artifacts.mark_failed(error)
            raise

    def record_train_config_source(self, train_config_source: str) -> None:
        """Record where a tuning-free run's hyperparameters came from.

        The run inherits the source run's tuning time unless it already has
        one, so its manifest reports the full cost of its hyperparameters.
        """
        self.start()
        try:
            manifest = self.artifacts.read_manifest()
            self.artifacts.update_manifest(
                provenance={
                    **manifest.get("provenance", {}),
                    "train_config_source": train_config_source,
                },
            )
            if not manifest["timings"].get("tuning_seconds"):
                self.artifacts.update_manifest(
                    timings={"tuning_seconds": source_tuning_seconds(train_config_source)}
                )
        except BaseException as error:
            self.artifacts.mark_failed(error)
            raise

    def run(
        self,
        trainer: Trainer,
        train: Any,
        validation: Any,
        test: Any,
        *,
        config: Mapping[str, Any],
        evaluator: Evaluator,
        tuning: TuningOutcome | None = None,
        data_generation_seconds: float = 0.0,
        preprocessing_seconds: float | None = None,
        complete: bool = True,
    ) -> ExperimentResult:
        """Train, evaluate and write the run's artifacts, then mark it completed.

        ``preprocessing_seconds``, when given, is recorded as the run's one-time
        preprocessing cost. ``evaluation_seconds`` is the wall time of the whole
        ``evaluator`` call, while the evaluator's ``inference_seconds`` covers
        model calls only.

        With ``complete=False`` the run stays ``running``: the caller does any
        follow-up work and then calls :meth:`complete` with the returned result.
        """
        self.start(timings={"data_generation_seconds": data_generation_seconds})
        try:
            self.artifacts.write_best_config(config)
            if tuning is None:
                if not self.artifacts.paths.tuning_trials.is_file():
                    self.artifacts.write_tuning_trials(())
                tuning_seconds = float(self.artifacts.read_manifest()["timings"].get("tuning_seconds") or 0.0)
            else:
                self.artifacts.write_tuning_trials(tuning.trials)
                tuning_seconds = tuning.tuning_seconds
            training = trainer.fit(train, validation, self.context)
            self.artifacts.write_history(training.history)
            canonical = self.context.paths.checkpoint(training.checkpoint.suffix or ".pt")
            if training.checkpoint.resolve() != canonical.resolve():
                self.artifacts.copy_checkpoint(training.checkpoint)
            parameter_count = int(
                training.metadata.get("n_params", training.metadata.get("parameter_count", 0))
            )
            executed_epochs = _resolve_executed_epochs(training)
            training_metadata = {
                **dict(training.metadata),
                "executed_epochs": executed_epochs,
                "best_epoch": int(training.best_epoch),
            }
            existing_provenance = _merge_provenance(
                self.artifacts.read_manifest().get("provenance"),
                self.context.provenance,
                preserve_tuning=tuning is None,
            )
            existing_provenance["executed_epochs"] = executed_epochs
            offline_timings = {"tuning_seconds": tuning_seconds, **training.timings}
            if preprocessing_seconds is not None:
                offline_timings["preprocessing_seconds"] = preprocessing_seconds
            self.artifacts.update_manifest(
                parameter_count=parameter_count,
                timings=offline_timings,
                training_metadata=training_metadata,
                provenance=existing_provenance,
            )
            started = time.perf_counter()
            evaluation = evaluator(trainer, test, self.context)
            evaluation_seconds = time.perf_counter() - started
            self.artifacts.write_metrics(evaluation.metrics)
            self.artifacts.write_reconstructions(**evaluation.reconstructions)
            self.artifacts.update_manifest(evaluation_metadata=dict(evaluation.metadata))
            result = ExperimentResult(
                self.context,
                training,
                evaluation,
                timings={
                    "data_generation_seconds": data_generation_seconds,
                    "tuning_seconds": tuning_seconds,
                    "final_training_seconds": float(training.timings.get("final_training_seconds", 0.0)),
                    "inference_seconds": evaluation.inference_seconds,
                    "evaluation_seconds": evaluation_seconds,
                },
            )
            if complete:
                self.artifacts.mark_completed(timings=result.timings)
            return result
        except BaseException as error:
            self.artifacts.mark_failed(error)
            raise

    def complete(self, result: ExperimentResult) -> None:
        """Mark a run completed that :meth:`run` left running (``complete=False``)."""
        try:
            self.artifacts.mark_completed(timings=result.timings)
        except BaseException as error:
            self.artifacts.mark_failed(error)
            raise

    def run_seeds(
        self,
        seeds: Sequence[int],
        train_one: SeedTrainer,
        *,
        config: Mapping[str, Any],
        tuning: TuningOutcome | None = None,
        train_config_source: str = "best",
        preprocessing_seconds: float | None = None,
    ) -> tuple[ExperimentResult, ...]:
        """Train ``config`` once per seed into ``<run>/seeds/<seed>/``.

        The parent run keeps tuning artifacts and records the child seeds in
        its manifest. Completed children are skipped so an interrupted or
        extended run can be resumed with the same ``--run-id``. Once members
        complete, saved hyperparameters must retain their keys and values,
        except for seed and epoch overrides.
        """
        if self.context.paths.is_seed_child:
            raise ValueError("run_seeds must be called on the parent run.")
        requested = tuple(int(seed) for seed in seeds)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("seeds must be non-empty and unique.")
        # Before touching any artifact, so a rejected resume leaves the group valid.
        self._check_seed_group_config(config)
        self.start(allow_completed=True)
        try:
            manifest = self.artifacts.read_manifest()
            merged_provenance = _merge_provenance(
                manifest.get("provenance"),
                self.context.provenance,
                requested_seeds=requested,
                preserve_tuning=tuning is None,
            )
            merged_provenance["train_config_source"] = train_config_source
            manifest_updates: dict[str, Any] = {"provenance": merged_provenance}
            if tuning is not None or manifest.get("tuning_seed") is None:
                resolved_tuning_seed = (
                    merged_provenance.get("tune_seed", self.context.seed)
                    if tuning is None
                    else self.context.seed
                )
                manifest_updates["tuning_seed"] = int(resolved_tuning_seed)
            self.artifacts.update_manifest(**manifest_updates)
            self.artifacts.write_best_config(config)
            if tuning is None:
                if not self.artifacts.paths.tuning_trials.is_file():
                    self.artifacts.write_tuning_trials(())
                tuning_seconds = float(
                    manifest["timings"].get("tuning_seconds") or 0.0
                ) or source_tuning_seconds(train_config_source)
            else:
                self.artifacts.write_tuning_trials(tuning.trials)
                tuning_seconds = tuning.tuning_seconds
            # Recorded before the seeds train, so a member can read the shared costs.
            shared_timings = {"tuning_seconds": tuning_seconds}
            if preprocessing_seconds is not None:
                shared_timings["preprocessing_seconds"] = preprocessing_seconds
            self.artifacts.update_manifest(timings=shared_timings)
            results: list[ExperimentResult] = []
            for seed in requested:
                child = self.context.seed_child(seed)
                child_store = ArtifactStore(child)
                if child_store.paths.manifest.is_file() and child_store.read_manifest()["status"] == "completed":
                    print(f"Seed {seed}: completed run exists at {child.paths.run_dir}; skipping.")
                    continue
                child_runner = ExperimentRunner(child, self.spec)
                results.append(train_one(child_runner, child, dict(config, seed=seed)))
            completed = self.completed_seeds()
            missing = [seed for seed in requested if seed not in completed]
            if missing:
                raise RuntimeError(f"Seeds {missing} did not produce completed runs.")
            training_seconds = 0.0
            inference_seconds = 0.0
            evaluation_seconds = 0.0
            executed_epochs_by_seed: dict[str, int] = {}
            for seed in completed:
                child_manifest = ArtifactStore(self.context.seed_child(seed)).read_manifest()
                timings = child_manifest["timings"]
                training_seconds += float(timings.get("final_training_seconds") or 0.0)
                inference_seconds += float(timings.get("inference_seconds") or 0.0)
                evaluation_seconds += float(timings.get("evaluation_seconds") or 0.0)
                child_executed = (child_manifest.get("training_metadata") or {}).get(
                    "executed_epochs"
                )
                if child_executed is None:
                    child_executed = (child_manifest.get("provenance") or {}).get(
                        "executed_epochs"
                    )
                if child_executed is not None:
                    executed_epochs_by_seed[str(seed)] = int(child_executed)
            updated_provenance = dict(self.artifacts.read_manifest().get("provenance") or {})
            if executed_epochs_by_seed:
                updated_provenance["executed_epochs_by_seed"] = executed_epochs_by_seed
            self.artifacts.update_manifest(
                seeds=list(completed),
                provenance=updated_provenance,
            )
            self.artifacts.mark_completed(
                timings={
                    "data_generation_seconds": float(manifest["timings"].get("data_generation_seconds") or 0.0),
                    "tuning_seconds": tuning_seconds,
                    "final_training_seconds": training_seconds,
                    "inference_seconds": inference_seconds,
                    "evaluation_seconds": evaluation_seconds,
                }
            )
            return tuple(results)
        except BaseException as error:
            self.artifacts.mark_failed(error)
            raise

    def _check_seed_group_config(self, config: Mapping[str, Any]) -> None:
        """Reject ``config`` if a completed member of this run trained another one."""
        trained = [
            (f"seed {seed}", ArtifactStore(self.context.seed_child(seed)).paths.best_config, False)
            for seed in self.completed_seeds()
        ]
        # Reuse the saved parent config, including trainer defaults for a flat
        # root. Its metrics remain part of the group even if an extension failed.
        if (trained or self.artifacts.paths.metrics.is_file()
                or (self.artifacts.paths.manifest.is_file()
                    and self.artifacts.read_manifest()["status"] == "completed")):
            trained.append(("the existing run", self.artifacts.paths.best_config, True))
        for label, path, require_same_keys in trained:
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as stream:
                differing = config_differences(config, json.load(stream), require_same_keys=require_same_keys)
            if differing:
                raise ValueError(
                    f"Cannot resume {self.context.paths.run_dir}: {label} was trained with "
                    f"different {', '.join(differing)}. Pass the original configuration "
                    "(--train-config best) or use a new --run-id."
                )

    def completed_seeds(self) -> tuple[int, ...]:
        """Return the sorted seeds with a completed child run on disk."""
        seeds_dir = self.context.paths.seeds_dir
        if not seeds_dir.is_dir():
            return ()
        completed = []
        for child in seeds_dir.iterdir():
            if not child.is_dir() or not child.name.isdigit():
                continue
            store = ArtifactStore(child)
            if store.paths.manifest.is_file() and store.read_manifest()["status"] == "completed":
                completed.append(int(child.name))
        return tuple(sorted(completed))


SeedTrainer = Callable[[ExperimentRunner, RunContext, dict[str, Any]], ExperimentResult]

__all__ = ["Evaluator", "ExperimentResult", "ExperimentRunner", "ExperimentSpec", "SeedTrainer"]
