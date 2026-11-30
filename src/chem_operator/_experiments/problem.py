"""Description of one operator-learning problem, shared by every model trained on it."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .artifacts import fingerprint_path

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

    def dataset_fingerprints(self, data_dir: Path) -> dict[str, str]:
        """Return the train, validation and test fingerprints of the files in *data_dir*."""
        data_dir = Path(data_dir)
        fingerprint = self.fingerprint or (
            lambda directory, split: fingerprint_path(directory / f"{self.problem_id}_{split}.h5")
        )
        return {name: fingerprint(data_dir, split) for name, split in FINGERPRINT_SPLITS}
