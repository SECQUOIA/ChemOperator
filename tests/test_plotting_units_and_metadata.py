"""Tests for colorbar physical units, case_metadata.json sidecars, and POD label formatting (#53)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.figure
import numpy as np
import pytest

from chem_operator._experiments.artifacts import ArtifactStore, build_manifest
from chem_operator._experiments.comparison import load_run
from chem_operator._experiments.metrics import MetricEvent
from chem_operator._experiments.types import RunContext
from chem_operator.plotting import (
    export_search_space_table,
    format_search_space_parameter,
    plot_deeponet_runs,
    plot_operator_fields,
    plot_selected_runs,
)


def test_plot_operator_fields_2d_adds_physical_units_to_colorbars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_labels: list[str] = []
    original = matplotlib.figure.Figure.savefig

    def _capture(self, path, *args, **kwargs):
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


def test_plot_operator_fields_1d_and_overlays_add_physical_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_ylabels: dict[str, list[str]] = {}
    original = matplotlib.figure.Figure.savefig

    def _capture(self, path, *args, **kwargs):
        captured_ylabels[Path(path).name] = [ax.get_ylabel() for ax in self.axes]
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
    assert captured_ylabels["profile_1d.png"] == ["T [K]", "X_0"]

    # Build two 1D runs to verify both _overlay and plot_deeponet_runs apply units
    def _make_1d_run(model_id: str, run_id: str) -> Path:
        ctx = RunContext.create(
            tmp_path / "runs_1d", problem="pfr_chain", model=model_id, run_id=run_id, seed=1
        )
        store = ArtifactStore(ctx)
        manifest = build_manifest(
            ctx,
            problem_id="pfr_chain",
            model_id=model_id,
            benchmark_protocol_id="deeponet-v1",
            dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
            fields=("T", "X_0"),
            channels=("T", "X_0"),
            units={"T": "K", "X_0": "-"},
            coordinates=("z",),
            selected_test_case_ids=(0,),
            parameter_count=16,
            tuning_budget={},
            project_root=tmp_path,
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
            labels=np.array(["T", "X_0"]),
            coordinates=z[None, :],
            reference=np.ones((1, 6, 2), dtype=np.float32),
            prediction=np.ones((1, 6, 2), dtype=np.float32) * 1.01,
        )
        store.write_torch_checkpoint({"state_dict": {}})
        return ctx.paths.run_dir

    r_don = _make_1d_run("deeponet", "r1")
    r_pod = _make_1d_run("pod_deeponet", "r2")
    plot_selected_runs((load_run(r_don), load_run(r_pod)), tmp_path / "sel_1d", cases=1)
    assert captured_ylabels["reconstruction_overlay.png"] == ["T [K]", "X_0"]

    plot_deeponet_runs(
        r_don,
        r_pod,
        selected_labels=("T", "X_0"),
        coordinate_label="z [m]",
        output_dir=tmp_path / "don_1d",
        cases=1,
    )
    assert captured_ylabels["test_reconstructions.png"] == ["T [K]", "X_0"]


def _make_2d_run(
    root: Path,
    model_id: str,
    run_id: str,
    *,
    case_ids: tuple[int, ...] = (0,),
    eval_case_params: dict[str, dict[str, float]] | None = None,
    prov_case_params: object | None = None,
    seed: int = 42,
    as_seed_child: bool = False,
) -> Path:
    ctx = RunContext.create(
        root,
        problem="pipe_flow_transient",
        model=model_id,
        run_id=run_id,
        seed=seed,
        provenance={"case_parameters": prov_case_params} if prov_case_params is not None else {},
    )
    if as_seed_child:
        parent_store = ArtifactStore(ctx)
        parent_manifest = build_manifest(
            ctx,
            problem_id="pipe_flow_transient",
            model_id=model_id,
            benchmark_protocol_id="operator-cartesian-v1",
            dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
            fields=("velocity",),
            channels=("velocity",),
            units={"velocity": "m/s"},
            coordinates=("t", "r"),
            selected_test_case_ids=case_ids,
            parameter_count=16,
            tuning_budget={},
            project_root=root,
            status="completed",
        )
        parent_manifest["seeds"] = [seed]
        parent_manifest["completed_at"] = "2026-01-01T00:00:00+00:00"
        parent_store.write_manifest(parent_manifest)
        parent_store.write_best_config({"width": 8})
        parent_store.write_tuning_trials(())
        target_ctx = ctx.seed_child(seed)
    else:
        target_ctx = ctx

    store = ArtifactStore(target_ctx)
    manifest = build_manifest(
        target_ctx,
        problem_id="pipe_flow_transient",
        model_id=model_id,
        benchmark_protocol_id="operator-cartesian-v1",
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
        fields=("velocity",),
        channels=("velocity",),
        units={"velocity": "m/s"},
        coordinates=("t", "r"),
        selected_test_case_ids=case_ids,
        parameter_count=16,
        tuning_budget={},
        project_root=root,
        status="completed",
    )
    manifest["completed_at"] = "2026-01-01T00:00:00+00:00"
    if eval_case_params is not None:
        manifest["evaluation_metadata"] = {
            "selected_test_case_parameters": eval_case_params
        }
    store.write_manifest(manifest)
    store.write_best_config({"width": 8})
    store.write_history((MetricEvent(1, "val", "relative_l2", 0.05),))
    store.write_metrics({"relative_l2": 0.04})
    store.write_tuning_trials(())
    n = len(case_ids)
    store.write_reconstructions(
        case_ids=np.array(case_ids),
        labels=np.array(["velocity"]),
        coordinate_names=np.array(["t", "r"]),
        t=np.repeat(np.linspace(0.0, 2.0, 5)[None, :], n, axis=0),
        r=np.repeat(np.linspace(0.0, 0.01, 4)[None, :], n, axis=0),
        reference=np.ones((n, 1, 5, 4), dtype=np.float32),
        prediction=np.ones((n, 1, 5, 4), dtype=np.float32) * 1.02,
    )
    store.write_torch_checkpoint({"state_dict": {}})
    return ctx.paths.run_dir


def test_plot_runs_propagates_units_parent_run_ids_and_nonsequential_case_params(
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
    # Multi-seed run with evaluation_metadata["selected_test_case_parameters"]
    run_a = _make_2d_run(
        runs_root,
        "fno",
        "run_alpha",
        case_ids=(5, 12),
        eval_case_params={
            "5": {"radius": 0.015, "length": 1.2, "pressure_drop": 55.0},
            "12": {"radius": 0.02, "length": 1.5, "pressure_drop": 70.0},
        },
        seed=42,
        as_seed_child=True,
    )
    # Run with a full-dataset sequence under provenance["case_parameters"] must NOT misindex!
    run_b = _make_2d_run(
        runs_root,
        "pod_deeponet",
        "run_beta",
        case_ids=(5, 12),
        prov_case_params=[{"radius": 999.0}, {"radius": 888.0}],
    )

    out_dir = tmp_path / "plots"
    saved = plot_selected_runs((load_run(run_a), load_run(run_b)), out_dir, cases=2)
    assert all(p.is_file() for p in saved)

    assert "velocity [m/s]" in colorbar_labels
    assert "|Error| [m/s]" in colorbar_labels

    # Multi-seed sidecar keeps parent run_id ("run_alpha"), NOT seed "42"
    meta_a = json.loads(
        (out_dir / "fno" / "run_alpha" / "case_metadata.json").read_text(encoding="utf-8")
    )
    assert meta_a["run_id"] == "run_alpha"
    assert meta_a["seed"] == 42
    assert meta_a["selected_test_case_ids"] == [5, 12]
    assert meta_a["cases"][0]["case_id"] == 5
    assert meta_a["cases"][0]["parameters"]["radius"] == pytest.approx(0.015)
    assert meta_a["cases"][1]["case_id"] == 12
    assert meta_a["cases"][1]["parameters"]["pressure_drop"] == pytest.approx(70.0)

    # Full-dataset sequence in provenance["case_parameters"] was NOT misindexed onto case_id 5
    meta_b = json.loads(
        (out_dir / "pod_deeponet" / "run_beta" / "case_metadata.json").read_text(encoding="utf-8")
    )
    assert "parameters" not in meta_b["cases"][0]

    # Comparison group records parent-aware run_ids and falls back to sibling when leader lacks params
    comp_meta = json.loads(
        (out_dir / "comparisons" / "group_1" / "case_metadata.json").read_text(encoding="utf-8")
    )
    assert comp_meta["models"] == ["fno", "pod_deeponet"]
    assert comp_meta["run_ids"] == ["run_alpha", "run_beta"]
    assert comp_meta["cases"][0]["parameters"]["radius"] == pytest.approx(0.015)

    # Reversed order (legacy run_beta without parameters first, run_alpha second) still populates parameters
    rev_out = tmp_path / "plots_reversed"
    plot_selected_runs((load_run(run_b), load_run(run_a)), rev_out, cases=1)
    rev_comp = json.loads(
        (rev_out / "comparisons" / "group_1" / "case_metadata.json").read_text(encoding="utf-8")
    )
    assert rev_comp["cases"][0]["parameters"]["radius"] == pytest.approx(0.015)


def test_evaluate_fields_case_parameter_extraction_on_cached_split_and_subset(
    tmp_path: Path,
) -> None:
    """evaluate_fields extracts exact case params from closed-reader CachedSplit and non-zero-offset Subsets."""
    import torch
    from torch import nn
    from torch.utils.data import Dataset, Subset

    from chem_operator._experiments.operator_workflow import (
        evaluate_fields,
        reader_split,
    )

    class _ClosableReader(Dataset):
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

        def __len__(self) -> int:
            return 15

        def __getitem__(self, idx: int) -> dict[str, Any]:
            if self.closed:
                raise RuntimeError("Reader already closed!")
            return {
                "metadata": {"params": {"radius": 0.001 + 0.00025 * idx, "case_tag": f"c{idx}"}},
                "constant_inputs": {"pressure_drop": torch.tensor(10.0 * (idx + 1))},
                "x": torch.ones(1, 4, dtype=torch.float32),
                "y": torch.ones(1, 4, dtype=torch.float32),
                "z": torch.linspace(0.0, 1.0, 4, dtype=torch.float32),
            }

    class _Adapter(Dataset):
        def __init__(self, reader: _ClosableReader) -> None:
            self.dataset = reader

        def __len__(self) -> int:
            return len(self.dataset)

        def physical_item(self, idx: int) -> dict[str, Any]:
            return self.dataset[idx]

        def __getitem__(self, idx: int) -> dict[str, Any]:
            raw = self.dataset[idx]
            return {"x": raw["x"], "y": raw["y"], "z": raw["z"]}

        def denormalize_output(self, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

    class _Id(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    ctx = RunContext.create(tmp_path, problem="toy", model="fno", run_id="sub", seed=0, device="cpu")
    trainer = SimpleNamespace(model=_Id(), config={"batch_size": 4})

    # 1. Closed-reader CachedSplit preserves parameters without touching closed reader
    with reader_split(_ClosableReader, _Adapter, cache=True) as cached_ds:
        assert cached_ds.source.dataset.closed is True
        out_cached = evaluate_fields(
            trainer, cached_ds, ctx, labels=("u",), coordinate_names=("z",), cases=2
        )
        assert out_cached.metadata["selected_test_case_parameters"]["0"]["radius"] == 0.001
        assert out_cached.metadata["selected_test_case_parameters"]["1"]["case_tag"] == "c1"

        # 2. Non-zero-offset Subset(cached_ds, [5, 12]) attributes params of indices 5 and 12 (not 0 and 1!)
        subset_ds = Subset(cached_ds, [5, 12])
        out_subset = evaluate_fields(
            trainer, subset_ds, ctx, labels=("u",), coordinate_names=("z",), cases=2
        )
        sel = out_subset.metadata["selected_test_case_parameters"]
        assert sel["0"]["case_tag"] == "c5"
        assert sel["0"]["radius"] == pytest.approx(0.001 + 0.00025 * 5)
        assert sel["1"]["case_tag"] == "c12"
        assert sel["1"]["radius"] == pytest.approx(0.001 + 0.00025 * 12)


def test_format_search_space_parameter_and_export_search_space_table(tmp_path: Path) -> None:
    plain = format_search_space_parameter("latent_width", 0)
    assert "POD rank" in plain and "99.9%" in plain
    assert format_search_space_parameter("latent_width", "0") == plain
    assert format_search_space_parameter("latent_width", np.int64(0)) == plain
    assert format_search_space_parameter("latent_width", np.float32(0.0)) == plain
    # Boolean False must NOT match integer 0 sentinel
    assert format_search_space_parameter("latent_width", False) == "False"
    assert format_search_space_parameter("latent_width", np.bool_(False)) == "False"
    assert format_search_space_parameter("latent_width", 32) == "32"
    assert format_search_space_parameter("width", 0) == "0"

    # LaTeX-safe output escapes % and _ properly and avoids broken nested math mode
    tex_val = format_search_space_parameter("latent_width", 0, latex=True)
    assert tex_val == r"auto (POD rank at $\tau_{\mathrm{POD}} = 99.9\%$)"

    # Exact LaTeX string assertions for categorical domains (no inner/outer $ collision!)
    domain = SimpleNamespace(categories=[0, 32])
    domain_tex = format_search_space_parameter("latent_width", domain, latex=True)
    assert domain_tex == r"$\{$auto (POD rank at $\tau_{\mathrm{POD}} = 99.9\%$), 32$\}$"

    act_domain = SimpleNamespace(categories=["gelu", "tanh"])
    assert format_search_space_parameter("activation", act_domain, latex=True) == r"$\{$gelu, tanh$\}$"

    # Export actual search_space.tex and verify booktabs LaTeX + JSON sidecar
    tex_path = tmp_path / "search_space.tex"
    meta_path = tmp_path / "search_space.json"
    export_search_space_table(
        {
            "POD-DeepONet": {
                "latent_width": 0,
                "learning_rate": SimpleNamespace(lower=1e-4, upper=5e-3),
            },
            "FNO": {
                "modes": [8, 16],
            },
        },
        tex_path,
        metadata_path=meta_path,
    )
    rendered = tex_path.read_text(encoding="utf-8")
    assert r"\toprule" in rendered and r"\bottomrule" in rendered
    assert r"latent\_width" in rendered
    assert r"auto (POD rank at $\tau_{\mathrm{POD}} = 99.9\%$)" in rendered
    assert " & 0 " not in rendered
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["pod_variance_threshold"] == pytest.approx(0.999)
    assert "POD rank" in meta["search_spaces"]["POD-DeepONet"]["latent_width"]
