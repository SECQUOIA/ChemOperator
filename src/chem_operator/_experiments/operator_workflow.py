"""Shared orchestration for model-owned operator experiments.

Scientific adapters and losses stay with their problem; this module owns run
identity, trial readers, CLI overrides, and portable evaluation arrays.
"""
from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import replace
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .device import synchronize_device
from .evaluation import (
    DEFAULT_EVALUATION_BATCH_SIZE,
    accepts_batch_size_kwarg,
    measure_prediction_forward,
    validate_non_negative_timing,
    validate_positive_batch_size,
)
from .runner import ExperimentRunner, ExperimentSpec
from .seeds import resolve_train_config, train_final
from .types import EvaluationOutcome
from .tuning import Tuner, RayRuntimeConfig, build_tuning_config
from .workflow import (
    WorkflowStages, add_run_arguments, add_workflow_arguments, final_epochs, parse_workflow_args,
    run_context_from_namespace, tuning_resources,
)
from .metrics import StreamingRegressionMetrics
from .problem import OperatorExperiment, OperatorProblem
from .data_loading import resolve_data_cache
from chem_operator._datasets.operator import case_count
from chem_operator._models.deeponet import relative_l2_loss


VARIANTS = ("data", "physics")


def parse_operator_args(problem: OperatorProblem, *, description=None, parser=None, variants=False):
    """Parse the standard operator CLI with the problem's defaults.

    ``--data-dir``, ``--runs-root``, ``--tune-epochs`` and ``--samples`` default to
    the problem's values. ``--epochs`` is an optional override of final-training
    epochs; read the resolved value with :func:`final_epochs`.

    ``--max-cases`` limits every split; ``--train-fraction`` (exclusive with it)
    limits only the training split, to ``args.train_cases`` cases counted from
    the problem's training file. Scripts read either limit with
    :func:`split_max_cases`.

    ``parser`` lets a script add its own flags first. ``variants=True`` adds
    ``--variant {data,physics,both}`` (default ``both``) for a script that trains
    a data-only and a physics-informed model, and sets ``args.variants`` to the
    variants to run, in order: ``("data", "physics")`` for ``both``.
    """
    parser = parser or argparse.ArgumentParser(description=description)
    add_workflow_arguments(parser)
    add_run_arguments(parser, default_runs_root=problem.runs_root)
    parser.add_argument("--data-dir", type=Path, default=problem.data_dir)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Final-training epochs (default: 2 x --tune-epochs).")
    parser.add_argument("--tune-epochs", type=int, default=problem.tune_epochs)
    parser.add_argument("--samples", type=int, default=problem.samples)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--max-cases", type=int, default=None, metavar="N",
                       help="Read only the first N cases of every split.")
    cases.add_argument("--train-fraction", type=float, default=None, metavar="F",
                       help="Train on the first ceil(F x N) of the N training cases, 0 < F <= 1; "
                            "validation and test stay whole.")
    if variants:
        parser.add_argument("--variant", choices=(*VARIANTS, "both"), default="both",
                            help="Train the data-only model, the physics-informed one, or both "
                                 "(default: both, data first).")
    args = parse_workflow_args(parser)
    if (args.epochs is not None and args.epochs < 1) or min(args.tune_epochs, args.samples) < 1:
        parser.error("Epochs and samples must be positive.")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive.")
    args.train_cases = None
    if args.train_fraction is not None:
        if not 0 < args.train_fraction <= 1:  # also rejects nan
            parser.error("--train-fraction must be in (0, 1].")
        path = problem.split_path(args.data_dir, "train")
        try:
            total = case_count(path)
        except (OSError, KeyError) as error:
            parser.error(f"--train-fraction cannot count the training cases in {path}: {error}")
        args.train_cases = train_case_count(args.train_fraction, total)
    if variants:
        args.variants = VARIANTS if args.variant == "both" else (args.variant,)
    return args


def train_case_count(fraction, total):
    """Return ceil(*fraction* x *total*), at least 1, ignoring float noise (0.1 x 240 is 24)."""
    return max(1, math.ceil(round(fraction * total, 9)))


def split_max_cases(args, split):
    """Return how many cases of *split* a script should read (``None`` for all).

    ``--max-cases`` limits every split. ``--train-fraction`` limits only
    ``"train"``, to the count :func:`parse_operator_args` resolved into
    ``args.train_cases``. Pass the split being opened; training-only reads
    such as normalizer or POD fits pass ``"train"``.
    """
    if split == "train" and getattr(args, "train_cases", None) is not None:
        return args.train_cases
    return args.max_cases


def case_provenance(args):
    """Return the manifest provenance of the case limits.

    ``max_cases`` is always recorded. ``train_fraction`` and ``train_cases`` are
    recorded only for ``--train-fraction`` runs, so other manifests are unchanged.
    """
    provenance = {"max_cases": args.max_cases}
    if getattr(args, "train_fraction", None) is not None:
        provenance.update(train_fraction=args.train_fraction, train_cases=args.train_cases)
    return provenance


def operator_spec(args, problem: OperatorProblem, model_id, *, protocol=None):
    """Return the run metadata of *model_id* on *problem*.

    ``protocol`` overrides the problem's default benchmark protocol for a task that
    is scored differently, such as one-step rollouts. The dataset fingerprints come
    from the problem's fingerprint function applied to ``--data-dir``.
    """
    return ExperimentSpec(
        problem_id=problem.problem_id, model_id=model_id,
        benchmark_protocol_id=problem.protocol if protocol is None else protocol,
        dataset_fingerprints=problem.dataset_fingerprints(args.data_dir),
        fields=problem.fields, channels=problem.channels, units=problem.units,
        coordinates=problem.coordinates,
        selected_test_case_ids=range(min(args.plot_cases, args.max_cases or args.plot_cases)),
        tuning_budget={"samples": args.samples, "epochs": args.tune_epochs},
        project_root=problem.project_root,
    )


class CachedSplit(Dataset):
    """Every sample of a dataset, computed once and kept in memory.

    Indexing returns the stored samples as they are; ``DataLoader`` batching
    copies them. Any other attribute is looked up on the source dataset, so
    adapter methods such as ``denormalize_output`` keep working. Those methods
    must not read the source's reader: :func:`reader_split` closes it once the
    samples are stored.

    Samples are computed with CPU as the default device, like the lazy reads
    inside the trainers, so a library that changed the default device (DeepXDE
    selects CUDA on import) cannot place the cache on a GPU.
    """

    def __init__(self, dataset):
        self.source = dataset
        with torch.device("cpu"):
            self.samples = [dataset[index] for index in range(len(dataset))]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]

    def __getattr__(self, name):
        # Only reached when normal lookup fails; never forward dunders or the
        # wrapper's own fields (unpickling looks some up before they exist).
        if name.startswith("__") or name in ("source", "samples"):
            raise AttributeError(name)
        return getattr(self.source, name)


@contextmanager
def reader_split(open_reader, wrap, *, cache=False):
    """Open one split: a reader and the dataset that wraps it.

    ``open_reader()`` returns the reader (anything with ``close()``, such as a
    ``ChemOperatorDataset``), and ``wrap(reader)`` returns the dataset the model
    sees. The reader is closed on exit, and also when ``wrap`` fails.

    With ``cache=True`` the wrapped dataset is evaluated once over every sample
    and the reader is closed before the split is yielded; the split is then a
    :class:`CachedSplit`. Apply ``--max-cases`` in ``open_reader`` (the reader's
    ``max_cases``), so only the selected cases are read and cached.
    """
    reader = open_reader()
    reader_open = True
    try:
        dataset = wrap(reader)
        if cache:
            dataset = CachedSplit(dataset)
            reader_open = False
            reader.close()
        yield dataset
    finally:
        if reader_open:
            reader.close()


@contextmanager
def opened_datasets(factory, splits):
    """Open ``splits`` with ``factory(split) -> ContextManager[Dataset]``.

    Every split opened is closed on exit, in reverse order. If a factory fails
    partway, the splits already open are closed. If closing one split fails,
    the others are still closed and the error is raised.
    """
    with ExitStack() as stack:
        datasets = []
        for split in splits:
            opened = factory(split)
            if not isinstance(opened, AbstractContextManager):
                raise TypeError(
                    "A dataset factory must return a context manager that yields the split "
                    f"(see reader_split); factory({split!r}) returned {type(opened).__name__}."
                )
            datasets.append(stack.enter_context(opened))
        yield tuple(datasets)


def operator_ray_runtime(ray_dir, *, cpus, gpus, runtime_env=None):
    """Local Ray runtime for operator tuning, with its temporary directory at *ray_dir*.

    Workers run in the driver's environment and import installed packages, so no
    ``runtime_env`` is needed locally. A caller targeting a remote cluster may pass
    one (for example Ray's ``working_dir``, ``py_modules`` or ``pip``); it is used unchanged.
    """
    return RayRuntimeConfig(temp_dir=Path(ray_dir).resolve(), num_cpus=cpus, num_gpus=gpus,
                            object_store_memory=100 * 1024**2, runtime_env=runtime_env)


def _resolve_preprocessing_timings(
    prep_seconds: float | None,
    prep_timings: Mapping[str, float] | None,
) -> tuple[float | None, dict[str, float] | None]:
    normalized_timings: dict[str, float] | None = None
    if prep_timings is not None:
        normalized_timings = {}
        for key, raw in prep_timings.items():
            normalized_timings[str(key)] = validate_non_negative_timing(
                raw, f"prep_timings[{key!r}]"
            )
    if prep_seconds is not None:
        total = validate_non_negative_timing(prep_seconds, "prep_seconds")
        return total, normalized_timings
    if normalized_timings is not None:
        return float(sum(normalized_timings.values())), normalized_timings
    return None, None


def run_operator(args, problem: OperatorProblem, experiment: OperatorExperiment, *, seed=42,
                 runtime_env=None, prep_seconds: float | None = None,
                 prep_timings: Mapping[str, float] | None = None):
    """Tune, train, and evaluate one operator model under the canonical artifact contract.

    ``experiment`` (an :class:`OperatorExperiment`) supplies the splits, trainer,
    search space, evaluator and tuning metric; ``problem`` supplies the run
    metadata and ``ray_dir``, Ray's temporary directory. The spec recorded in the
    manifest is :func:`operator_spec` of the two, with ``experiment.protocol``
    overriding the problem's protocol when given.

    ``--data-cache`` is resolved first, from ``experiment.open_split(split, False)``
    (see :func:`resolve_data_cache`); every split is then opened with the result.

    Tuning trials and final training both build their trainer with
    ``experiment.make_trainer(config, context)``. The library sets
    ``config["seed"]`` to the context seed and ``config["epochs"]`` to
    ``--tune-epochs`` in trials and to :func:`final_epochs` in final training.

    Two metrics have separate roles. ``experiment.tune_metric`` is the reported key
    that ASHA and Optuna minimize across trials; the tuner checks that the trainer
    reports it before any trial runs. The trainer's own checkpoint metric
    (``OperatorTrainer(checkpoint_metric=...)``) picks the kept epoch within each
    training run. Test metrics come from ``experiment.evaluate`` and play no part
    in either.

    Each final-training run (one per seed with ``--seeds``) opens the splits,
    trains, evaluates and writes its artifacts, closes the splits, calls
    ``experiment.after_run(trainer, result)`` if given, and only then is marked
    completed. If ``after_run`` raises or is interrupted, the run is marked failed.

    ``prep_seconds`` and ``prep_timings`` persist offline preprocessing time
    (such as normalizer fitting and incremental POD basis construction) into
    ``manifest["timings"]["preprocessing_seconds"]`` and
    ``manifest["provenance"]["preprocessing_timings"]``.

    ``seed`` is the default run seed; ``--tune-seed`` overrides it. Tuning
    resources come from the ``--cpus-per-trial``, ``--gpus-per-trial``,
    ``--concurrent-trials`` and ``--time-budget`` flags. ``runtime_env`` is passed
    to Ray unchanged (for example for a remote cluster).
    """
    resolved_prep_seconds, resolved_prep_timings = _resolve_preprocessing_timings(
        prep_seconds, prep_timings
    )
    resolve_data_cache(args, lambda split: experiment.open_split(split, False))

    def open_splits(splits):
        return opened_datasets(lambda split: experiment.open_split(split, args.cache_data), splits)

    stages = WorkflowStages.from_namespace(args)
    spec = operator_spec(args, problem, experiment.model_id, protocol=experiment.protocol)
    provenance: dict[str, object] = case_provenance(args)
    if resolved_prep_timings is not None:
        provenance["preprocessing_timings"] = resolved_prep_timings
    context = run_context_from_namespace(args, problem=problem.problem_id, model=experiment.model_id,
                                         seed=seed, provenance=provenance)
    # Only the length is needed, so the test split is opened without caching.
    with opened_datasets(lambda split: experiment.open_split(split, False), ("test",)) as (test,):
        spec = replace(spec, selected_test_case_ids=range(min(args.plot_cases, len(test))))
    runner = ExperimentRunner(context, spec)

    def trial_data(_context):
        return open_splits(("train", "valid"))

    def trial_trainer(config, *, context):
        return experiment.make_trainer(config, context)

    tuning = None
    if stages.tune:
        print("Tuning...")
        if resolved_prep_seconds is not None:
            runner.start(timings={"preprocessing_seconds": resolved_prep_seconds})
        tuner = Tuner(trial_trainer, experiment.search_space, dataset_factory=trial_data,
                      config=build_tuning_config(
                          metric=experiment.tune_metric, samples=args.samples, epochs=args.tune_epochs,
                          seed=context.seed, device=context.device, **tuning_resources(args),
                          temp_dir=problem.ray_dir, runtime_env=runtime_env))
        tuning = runner.tune(tuner, None, None)
    if stages.train:
        print("Training...")
        config, source = resolve_train_config(stages.train_config, runner, tuning=tuning)
        config["epochs"] = final_epochs(args)

        def train_one(run_runner, run_context, run_config):
            trainer = experiment.make_trainer(dict(run_config, seed=run_context.seed), run_context)
            with open_splits(("train", "valid", "test")) as (train, valid, test):
                result = run_runner.run(trainer, train, valid, test,
                                        config=trainer.resolved_config(), evaluator=experiment.evaluate,
                                        tuning=tuning if run_runner is runner else None,
                                        preprocessing_seconds=resolved_prep_seconds if run_runner is runner else None,
                                        complete=False)
            if experiment.after_run is not None:
                try:
                    experiment.after_run(trainer, result)
                except BaseException as error:
                    run_runner.artifacts.mark_failed(error)
                    raise
            run_runner.complete(result)
            return result

        train_final(runner, stages, config=config, tuning=tuning, train_one=train_one,
                    train_config_source=source, preprocessing_seconds=resolved_prep_seconds)
    print(f"Run artifacts: {context.paths.run_dir}")
    return context


def unwrap_dataset(data):
    return unwrap_dataset(data.dataset) if isinstance(data, Subset) else data


def evaluate_fields(trainer, data, context, *, labels, coordinate_names, cases=2, extra_metrics=None,
                    predict=None, batch_size=DEFAULT_EVALUATION_BATCH_SIZE, normalized_relative_l2=False):
    """Stream physical-unit scores and save only bounded case reconstructions.

    ``predict(trainer, data, context)`` may supply the complete normalized
    channel-first prediction in one timed call instead of batched model
    forwards. ``normalized_relative_l2`` adds the mean per-case relative L2
    in normalized space, overall and per label.
    """
    dataset = unwrap_dataset(data)
    metrics = StreamingRegressionMetrics()
    per_field = [StreamingRegressionMetrics() for _ in labels]
    arrays = {"case_ids": [], "reference": [], "prediction": []}
    arrays.update({axis: [] for axis in coordinate_names})
    per_case, per_case_fields = [], []
    if batch_size is None:
        batch_size = validate_positive_batch_size(trainer.config["batch_size"])
    else:
        batch_size = validate_positive_batch_size(batch_size)
    eval_started = time.perf_counter()
    inference_seconds = 0.0
    predict_wall_seconds: float | None = None
    inference_scope = "model_forward"
    recorded_batch_size: int | None = batch_size
    # DeepXDE can change PyTorch's default device; keep freshly read references on CPU.
    with torch.no_grad(), torch.device("cpu"):
        if predict is None:
            model = trainer.model.to(context.device).eval()
            predicted, offset = None, 0
        else:
            if not accepts_batch_size_kwarg(predict):
                recorded_batch_size = None
            raw_predicted, inference_seconds, predict_wall_seconds, inference_scope = (
                measure_prediction_forward(
                    trainer,
                    predict,
                    data,
                    context,
                    batch_size=batch_size,
                )
            )
            predicted, offset = raw_predicted.detach().cpu(), 0
            if len(predicted) != len(data):
                raise ValueError(f"predict returned {len(predicted)} cases for {len(data)} references.")
        for batch in DataLoader(data, batch_size=batch_size):
            target = batch["y"]
            if predicted is None:
                inputs = batch["x"].to(context.device)
                synchronize_device(context.device)
                forward_started = time.perf_counter()
                output = model(inputs)
                synchronize_device(context.device)
                inference_seconds += time.perf_counter() - forward_started
                normalized = output.detach().cpu()
            else:
                normalized = predicted[offset:offset + len(target)]
                offset += len(target)
            if normalized_relative_l2:
                per_case.append(relative_l2_loss(normalized, target, reduction="none", eps=1.0e-8))
                per_case_fields.append(relative_l2_loss(
                    normalized.flatten(0, 1), target.flatten(0, 1), reduction="none", eps=1.0e-8,
                ).reshape(target.shape[:2]))
            prediction = dataset.denormalize_output(normalized)
            reference = dataset.denormalize_output(target)
            metrics.update(prediction, reference)
            for index, metric in enumerate(per_field):
                metric.update(prediction[:, index], reference[:, index])
            take = min(cases - len(arrays["case_ids"]), len(reference))
            for index in range(max(0, take)):
                arrays["case_ids"].append(len(arrays["case_ids"]))
                arrays["reference"].append(reference[index].numpy())
                arrays["prediction"].append(prediction[index].numpy())
                for axis in coordinate_names:
                    arrays[axis].append(batch[axis][index].numpy())
    scores = metrics.compute()
    for label, metric in zip(labels, per_field):
        scores.update({f"{label}/{key}": value for key, value in metric.compute().items()})
    if normalized_relative_l2:
        scores["normalized_relative_l2"] = float(torch.cat(per_case).mean())
        fields = torch.cat(per_case_fields).mean(dim=0)
        scores.update({f"normalized_relative_l2_{label}": float(fields[index])
                       for index, label in enumerate(labels)})
    if extra_metrics:
        scores.update(extra_metrics(trainer, data, context))
    evaluation_seconds = time.perf_counter() - eval_started
    eval_meta: dict[str, Any] = {
        "evaluation_seconds": evaluation_seconds,
        "inference_scope": inference_scope,
        "inference_batch_size": recorded_batch_size,
    }
    if predict_wall_seconds is not None:
        eval_meta["predict_wall_seconds"] = predict_wall_seconds
    return EvaluationOutcome(
        scores,
        {**{key: np.asarray(value) for key, value in arrays.items()},
         "labels": np.asarray(labels), "coordinate_names": np.asarray(coordinate_names)},
        inference_seconds,
        metadata=eval_meta,
    )
