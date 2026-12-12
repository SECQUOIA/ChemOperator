"""Tests for the experiments package's project root and entry-point defaults."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import experiments.paths as experiment_paths
import pytest
from experiments.paths import (
    PROJECT_ROOT_ENV,
    ExamplePaths,
    example_paths,
    problem_paths,
    project_root,
)

# The workspace root, found from this file's place in the repo (experiments/tests/).
REPO = Path(__file__).resolve().parents[2]


def fake_package(tmp_path: Path, *, workspace: bool) -> Path:
    """Lay out ``<ws>/experiments/src/experiments/paths.py`` and return that file."""
    workspace_root = tmp_path / "ws"
    member = workspace_root / "experiments"
    module = member / "src" / "experiments" / "paths.py"
    module.parent.mkdir(parents=True)
    module.touch()
    # The member's own pyproject.toml must not count as the project root.
    (member / "pyproject.toml").write_text('[project]\nname = "experiments"\n')
    table = '[tool.uv.workspace]\nmembers = ["experiments"]\n' if workspace else ""
    (workspace_root / "pyproject.toml").write_text(f'[project]\nname = "lib"\n{table}')
    return module


def test_default_root_is_this_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ROOT_ENV, raising=False)
    assert project_root() == REPO


def test_empty_setting_falls_back_to_the_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROJECT_ROOT_ENV, "")
    assert project_root() == REPO


def test_workspace_root_skips_the_member_pyproject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(PROJECT_ROOT_ENV, raising=False)
    monkeypatch.setattr(experiment_paths, "__file__", str(fake_package(tmp_path, workspace=True)))
    assert project_root() == (tmp_path / "ws").resolve()


def test_missing_workspace_asks_for_the_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(PROJECT_ROOT_ENV, raising=False)
    monkeypatch.setattr(experiment_paths, "__file__", str(fake_package(tmp_path, workspace=False)))
    with pytest.raises(FileNotFoundError, match=PROJECT_ROOT_ENV):
        project_root()


def test_setting_overrides_the_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(tmp_path))
    assert project_root() == tmp_path.resolve()

    script = REPO / "experiments" / "src" / "experiments" / "pfr" / "fno.py"
    paths = example_paths(script, "pfr")
    assert paths.root == tmp_path.resolve()
    assert paths.data == tmp_path.resolve() / "datasets" / "pfr"
    assert paths.ray == tmp_path.resolve() / ".ray"
    assert paths.example == script.parent


def test_setting_must_be_a_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(tmp_path / "missing"))
    with pytest.raises(NotADirectoryError, match=PROJECT_ROOT_ENV):
        project_root()


def test_problem_paths_follow_the_project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(tmp_path))
    root = tmp_path.resolve()
    assert problem_paths("packed_bed_1D") == {
        "project_root": root,
        "data_dir": root / "datasets" / "packed_bed_1D",
        "runs_root": root / "artifacts" / "runs",
        "ray_dir": root / ".ray",
    }
    external = tmp_path / "external-data"
    assert problem_paths(external)["data_dir"] == external


def project_tree(tmp_path: Path) -> tuple[Path, Path]:
    """Create a project root and a script inside an experiments package below it."""
    root = tmp_path / "project"
    package = root / "experiments" / "src" / "experiments"
    script = package / "pipe_flow_transient" / "field_fno.py"
    script.parent.mkdir(parents=True)
    script.touch()
    return root, script


def test_from_script_builds_conventional_paths_below_root(tmp_path: Path) -> None:
    root, script = project_tree(tmp_path)

    paths = ExamplePaths.from_script(script, dataset="pipe_flow_transient", root=root)

    assert paths.root == root
    assert paths.datasets == root / "datasets"
    assert paths.data == root / "datasets" / "pipe_flow_transient"
    assert paths.example == script.parent
    assert paths.output == paths.example / "results" / "field_fno"
    assert paths.plots == root / "artifacts" / "plots"
    assert paths.ray == root / ".ray"


def test_absolute_dataset_and_resolve_paths_are_preserved(tmp_path: Path) -> None:
    root, script = project_tree(tmp_path)
    external = tmp_path / "external-data"
    paths = ExamplePaths.from_script(script, dataset=external, root=root)

    assert paths.data == external
    assert paths.resolve(external) == external
    assert paths.resolve("relative/output") == root / "relative/output"


def test_dataset_is_optional(tmp_path: Path) -> None:
    root, script = project_tree(tmp_path)

    assert ExamplePaths.from_script(script, root=root).data is None


def test_root_is_explicit_and_need_not_contain_the_script(tmp_path: Path) -> None:
    """``from_script`` never infers a project layout from where the script lives."""
    _, script = project_tree(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    with pytest.raises(TypeError, match="root"):
        ExamplePaths.from_script(script)  # pylint: disable=missing-kwoa

    paths = ExamplePaths.from_script(script, dataset="pfr", root=elsewhere)
    assert paths.root == elsewhere
    assert paths.data == elsewhere / "datasets" / "pfr"
    assert paths.example == script.parent


@pytest.mark.parametrize("preset", (None, "pdf"))
def test_package_import_defaults_matplotlib_backend(preset: str | None) -> None:
    env = {key: value for key, value in os.environ.items()
           if key not in {"MPLBACKEND", "MPLCONFIGDIR"}}
    if preset is not None:
        env["MPLBACKEND"] = preset
    result = subprocess.run(
        [sys.executable, "-c",
         "import os, experiments; print(os.environ['MPLBACKEND'], os.environ['MPLCONFIGDIR'])"],
        cwd=REPO, env=env, capture_output=True, text=True, check=True,
    )
    assert result.stdout.split() == [preset or "Agg", "/tmp/matplotlib"]
