"""Tests for colorbar physical units, case_metadata.json sidecars, and POD label formatting (#53)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.figure
import numpy as np
import pytest

from chem_operator._experiments.artifacts import ArtifactStore, build_manifest
from chem_operator._experiments.metrics import MetricEvent
from chem_operator._experiments.types import RunContext
from chem_operator._models.deeponet import format_search_space_parameter
from chem_operator.plotting import plot_operator_fields, plot_operator_runs, plot_selected_runs
from chem_operator._experiments.comparison import load_run


def test_plot_operator_fields_2d_adds_physical_units_to_colorbars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_labels: list[str] = []
    original = matplotlib.figure.Figure.savefig

    def _capture(self, path, *args, **kwargs):
        # Colorbar axes are appended after the 3 main subplot axes.
        for ax in self.axes[3:]:
            captured_labels.append(ax.get_ylabel())
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture)

    t = np.linspace(0.0, 1.0, 5)
    r = np.linspace(0.0, 0.01, 4)
    ref = np.ones((1, 5, 4), dtype=np.float32)
    pred = ref * 1.1

    out = plot_operator_fields(
        tmp_path / "transient_pipe.png",
        ref,
        pred,
        ["velocity"],
        [t, r],
        ["t", "r"],
        units={"velocity": "m/s"},
    )
    assert out.is_file()
    assert captured_labels == ["velocity [m/s]", "velocity [m/s]", "|Error| [m/s]"]

    # Dimensionless "-" unit omits brackets cleanly
    captured_labels.clear()
    plot_operator_fields(
        tmp_path / "dimensionless.png",
        ref,
        pred,
        ["X_H2"],
        [t, r],
        ["t", "r"],
        units={"X_H2": "-"},
    )
    assert captured_labels == ["X_H2", "X_H2", "|Error|"]


def test_plot_operator_fields_1d_adds_physical_units_to_ylabel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_ylabels: list[str] = []
    original = matplotlib.figure.Figure.savefig

    def _capture(self, path, *args, **kwargs):
        captured_ylabels.extend(ax.get_ylabel() for ax in self.axes)
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture)

    z = np.linspace(0.0, 1.0, 6)
    ref = np.ones((2, 6), dtype=np.float32)
    pred = ref * 1.05
    plot_operator_fields(
        tmp_path / "profile_1d.png",
        ref,
        pred,
        ["T", "X_0"],
        [z],
        ["z"],
        units={"T": "K", "X_0": "-"},
    )
    assert captured_ylabels == ["T [K]", "X_0"]


def _make_2d_run(root: Path, model_id: str, run_id: str) -> Path:
    ctx = RunContext.create(
        root,
        problem="pipe_flow_transient",
        model=model_id,
        run_id=run_id,
        seed=42,
        provenance={
            "case_parameters": {
                "0": {"radius": 0.01, "length": 1.0, "pressure_drop": 50.0},
            }
        },
    )
    store = ArtifactStore(ctx)
    manifest = build_manifest(
        ctx,
        problem_id="pipe_flow_transient",
        model_id=model_id,
        benchmark_protocol_id="operator-cartesian-v1",
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
        fields=("velocity",),
        channels=("velocity",),
        units={"velocity": "m/s"},
        coordinates=("t", "r"),
        selected_test_case_ids=(0,),
        parameter_count=16,
        tuning_budget={},
        project_root=root,
        status="completed",
    )
    manifest["completed_at"] = "2026-01-01T00:00:00+00:00"
    store.write_manifest(manifest)
    store.write_best_config({"width": 8})
    store.write_history((MetricEvent(1, "val", "relative_l2", 0.05),))
    store.write_metrics({"relative_l2": 0.04})
    store.write_tuning_trials(())
    store.write_reconstructions(
        case_ids=np.array([0]),
        labels=np.array(["velocity"]),
        coordinate_names=np.array(["t", "r"]),
        t=np.linspace(0.0, 2.0, 5)[None, :],
        r=np.linspace(0.0, 0.01, 4)[None, :],
        reference=np.ones((1, 1, 5, 4), dtype=np.float32),
        prediction=np.ones((1, 1, 5, 4), dtype=np.float32) * 1.02,
    )
    store.write_torch_checkpoint({"state_dict": {}})
    return ctx.paths.run_dir


def test_plot_runs_propagates_units_and_writes_case_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    colorbar_labels: list[str] = []
    original = matplotlib.figure.Figure.savefig

    def _capture(self, path, *args, **kwargs):
        if Path(path).name == "case_00.png":
            colorbar_labels.extend(ax.get_ylabel() for ax in self.axes[3:])
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture)

    runs_root = tmp_path / "runs"
    run_a = _make_2d_run(runs_root, "fno", "r1")
    run_b = _make_2d_run(runs_root, "pod_deeponet", "r2")

    out_dir = tmp_path / "plots"
    saved = plot_selected_runs((load_run(run_a), load_run(run_b)), out_dir, cases=1)
    assert all(p.is_file() for p in saved)

    # Colorbar labels propagated from manifest["units"]
    assert "velocity [m/s]" in colorbar_labels
    assert "|Error| [m/s]" in colorbar_labels

    # Per-run case_metadata.json exists and records case_00 parameters & coordinate bounds
    meta_a = json.loads((out_dir / "fno" / "r1" / "case_metadata.json").read_text(encoding="utf-8"))
    assert meta_a["problem_id"] == "pipe_flow_transient"
    assert meta_a["units"] == {"velocity": "m/s"}
    assert meta_a["selected_test_case_ids"] == [0]
    assert meta_a["cases"][0]["case_id"] == 0
    assert meta_a["cases"][0]["figures"] == ["case_00.png"]
    assert meta_a["cases"][0]["coordinate_bounds"]["t"]["max"] == pytest.approx(2.0)
    assert meta_a["cases"][0]["coordinate_bounds"]["r"]["max"] == pytest.approx(0.01)
    assert meta_a["cases"][0]["parameters"]["radius"] == pytest.approx(0.01)

    # Comparison group also persists case_metadata.json
    comp_meta = json.loads(
        (out_dir / "comparisons" / "group_1" / "case_metadata.json").read_text(encoding="utf-8")
    )
    assert comp_meta["models"] == ["fno", "pod_deeponet"]
    assert comp_meta["selected_test_case_ids"] == [0]
    assert comp_meta["cases"][0]["parameters"]["pressure_drop"] == pytest.approx(50.0)


def test_format_search_space_parameter_labels_pod_auto_rank() -> None:
    label = format_search_space_parameter("latent_width", 0)
    assert "POD rank" in label
    assert "99.9%" in label
    assert format_search_space_parameter("latent_width", 32) == "32"
    assert format_search_space_parameter("width", 0) == "0"
