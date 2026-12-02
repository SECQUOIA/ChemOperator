"""Locate the project directory that holds ``datasets/``, ``artifacts/`` and ``.ray/``."""

from __future__ import annotations

from dataclasses import dataclass
import os
from os import PathLike
from pathlib import Path
import tomllib

PROJECT_ROOT_ENV = "EXPERIMENTS_PROJECT_ROOT"

StrPath = str | PathLike[str]


@dataclass(frozen=True)
class ExamplePaths:
    """Project, dataset, and output paths derived from an example script."""

    root: Path
    example: Path
    output: Path
    data: Path | None

    @property
    def datasets(self) -> Path:
        """Return the project-level dataset directory."""
        return self.root / "datasets"

    @property
    def plots(self) -> Path:
        """Return the project-level plot directory, keyed by problem ID below it."""
        return self.root / "artifacts" / "plots"

    @property
    def ray(self) -> Path:
        """Return the project-level Ray temporary directory."""
        return self.root / ".ray"

    @classmethod
    def from_script(
        cls,
        script_file: StrPath,
        dataset: StrPath | None = None,
        *,
        root: StrPath,
    ) -> "ExamplePaths":
        """Build paths for *script_file* below the caller-supplied project *root*.

        A relative *dataset* is resolved below ``root / "datasets"``.
        """
        script = Path(script_file).resolve()
        root = Path(root).resolve()
        example = script.parent
        return cls(
            root=root,
            example=example,
            output=example / "results" / script.stem,
            data=None if dataset is None else _dataset_dir(root, dataset),
        )

    def resolve(self, path: StrPath) -> Path:
        """Resolve a user or configuration path relative to the project root."""
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.root / candidate


def project_root() -> Path:
    """Return ``$EXPERIMENTS_PROJECT_ROOT``, or else the uv workspace root above this package.

    The workspace root is the nearest directory whose ``pyproject.toml`` declares
    ``[tool.uv.workspace]``. A member's own ``pyproject.toml`` (such as
    ``experiments/pyproject.toml``) does not count.
    """
    configured = os.environ.get(PROJECT_ROOT_ENV)
    if configured:
        root = Path(configured).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"{PROJECT_ROOT_ENV}={configured!r} is not a directory.")
        return root
    package = Path(__file__).resolve().parent
    for directory in package.parents:
        if _declares_workspace(directory / "pyproject.toml"):
            return directory
    raise FileNotFoundError(
        f"No uv workspace root above {package}. Set {PROJECT_ROOT_ENV} to the directory "
        "that holds datasets/ and artifacts/."
    )


def example_paths(script_file: StrPath, dataset: StrPath | None = None) -> ExamplePaths:
    """Return :class:`ExamplePaths` for *script_file*, rooted at :func:`project_root`."""
    return ExamplePaths.from_script(script_file, dataset, root=project_root())


def problem_paths(dataset: StrPath) -> dict[str, Path]:
    """Return the path fields of an ``OperatorProblem``, rooted at :func:`project_root`.

    A relative *dataset* directory is resolved below ``<root>/datasets``. Runs go
    to ``<root>/artifacts/runs`` and Ray's temporary files to ``<root>/.ray``.
    """
    root = project_root()
    return {
        "project_root": root,
        "data_dir": _dataset_dir(root, dataset),
        "runs_root": root / "artifacts" / "runs",
        "ray_dir": root / ".ray",
    }


def _dataset_dir(root: Path, dataset: StrPath) -> Path:
    candidate = Path(dataset)
    return candidate if candidate.is_absolute() else root / "datasets" / candidate


def _declares_workspace(pyproject: Path) -> bool:
    if not pyproject.is_file():
        return False
    with pyproject.open("rb") as stream:
        return "workspace" in tomllib.load(stream).get("tool", {}).get("uv", {})
