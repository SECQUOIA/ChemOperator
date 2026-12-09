"""What :func:`run_operator` needs: one problem, and one model's experiment on it."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .artifacts import fingerprint_path

if TYPE_CHECKING:
    from .runner import ExperimentResult
    from .types import EvaluationOutcome, RunContext, Trainer

# (key in a spec's dataset_fingerprints, split name in the dataset files)
FINGERPRINT_SPLITS = (("train", "train"), ("validation", "valid"), ("test", "test"))


@dataclass(frozen=True, kw_only=True)
class OperatorProblem:
    """What every model trained on one problem shares: identity, metadata, defaults and paths.

    ``problem_id`` names the problem in run directories and manifests. It is also
    the stem of the split files, ``data_dir / f"{problem_id}_{split}.h5"`` for the
    splits ``train``, ``valid`` and ``test``.

    ``fields``, ``units``, ``coordinates`` and ``channels`` (default: ``fields``)
    describe the predicted outputs. ``protocol`` is the default benchmark
    protocol ID; a task with a different protocol overrides it in
    :func:`operator_spec`.

    ``fingerprint(data_dir, split)`` identifies one split's data in the manifest.
    By default it is :func:`fingerprint_path` of the split file. A problem that
    transforms the files before any model sees them, for example by resampling,
    passes a function that also covers those settings.

    ``tune_epochs`` and ``samples`` are the defaults of ``--tune-epochs`` and
    ``--samples``. Final training always uses :func:`final_epochs`.

    The paths are explicit, and the library never derives one from another or from
    a script location. ``data_dir`` and ``runs_root`` are the defaults of
    ``--data-dir`` and ``--runs-root``, ``ray_dir`` is Ray's temporary directory,
    and ``project_root`` is recorded in each run manifest.

    Tuning resources are not part of a problem; they come from the CLI flags.
    """

    problem_id: str
    fields: Sequence[str]
    units: Mapping[str, str]
    coordinates: Sequence[str] | Mapping[str, Sequence[str]]
    protocol: str
    tune_epochs: int
    samples: int
    project_root: Path
    data_dir: Path
    runs_root: Path
    ray_dir: Path
    channels: Sequence[str] | Mapping[str, Sequence[str]] | None = None
    fingerprint: Callable[[Path, str], str] | None = None

    def __post_init__(self) -> None:
        for name in ("problem_id", "protocol"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be non-empty.")
        if not self.fields:
            raise ValueError("fields must be non-empty.")
        for name in ("tune_epochs", "samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        object.__setattr__(self, "fields", tuple(self.fields))
        object.__setattr__(self, "units", dict(self.units))
        if self.channels is None:
            object.__setattr__(self, "channels", self.fields)
        for name in ("project_root", "data_dir", "runs_root", "ray_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)))

    def split_path(self, data_dir: Path, split: str) -> Path:
        """Return the file of one split (``train``, ``valid`` or ``test``) in *data_dir*."""
        return Path(data_dir) / f"{self.problem_id}_{split}.h5"

    def dataset_fingerprints(self, data_dir: Path) -> dict[str, str]:
        """Return the train, validation and test fingerprints of the files in *data_dir*."""
        data_dir = Path(data_dir)
        fingerprint = self.fingerprint or (
            lambda directory, split: fingerprint_path(self.split_path(directory, split))
        )
        return {name: fingerprint(data_dir, split) for name, split in FINGERPRINT_SPLITS}


@dataclass(frozen=True, kw_only=True)
class OperatorExperiment:
    """One model on one problem: the pieces :func:`run_operator` calls.

    ``open_split(split, cache)`` returns a context manager that yields the dataset
    for ``"train"``, ``"valid"`` or ``"test"``; build it with :func:`reader_split`
    and pass ``cache`` on to it. It applies ``--max-cases`` at its reader
    (``ChemOperatorDataset(max_cases=)``). :func:`run_operator` decides ``cache``
    from ``--data-cache``.

    ``make_trainer(config, context)`` builds the trainer for tuning trials and for
    final training. The library sets ``config["seed"]`` and ``config["epochs"]``,
    so ``search_space`` sets neither. The trainer also picks the kept epoch with its
    own checkpoint metric (``OperatorTrainer(checkpoint_metric=...)``).

    ``evaluate(trainer, data, context)`` scores the test split and returns an
    :class:`EvaluationOutcome`.

    ``tune_metric`` is the reported key that ASHA and Optuna minimize across
    trials, for example ``"best_valid_relative_l2"``. ``protocol`` overrides the
    problem's benchmark protocol for a task scored differently, such as one-step
    rollouts.

    ``after_run(trainer, result)`` runs once per final-training run (once per seed
    with ``--seeds``), after the splits are closed and before the run is marked
    completed. If it raises, the run is marked failed. It never runs with
    ``--no-train``.
    """

    model_id: str
    open_split: Callable[[str, bool], AbstractContextManager[Any]]
    make_trainer: Callable[[dict[str, Any], RunContext], Trainer]
    search_space: Mapping[str, Any]
    evaluate: Callable[[Trainer, Any, RunContext], EvaluationOutcome]
    tune_metric: str
    protocol: str | None = None
    after_run: Callable[[Trainer, ExperimentResult], None] | None = None

    def __post_init__(self) -> None:
        for name in ("model_id", "tune_metric"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        if self.protocol is not None and (not isinstance(self.protocol, str) or not self.protocol.strip()):
            raise ValueError("protocol must be a non-empty string when given.")
        for name in ("open_split", "make_trainer", "evaluate"):
            if not callable(getattr(self, name)):
                raise TypeError(f"{name} must be callable.")
        if self.after_run is not None and not callable(self.after_run):
            raise TypeError("after_run must be callable when given.")
        if not isinstance(self.search_space, Mapping):
            raise TypeError("search_space must be a mapping.")
        object.__setattr__(self, "search_space", dict(self.search_space))
