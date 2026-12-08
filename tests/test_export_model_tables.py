"""End-to-end tests for paper/export_model_tables.py (#46)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from chem_operator._experiments.artifacts import ArtifactStore, build_manifest
from chem_operator._experiments.metrics import MetricEvent
from chem_operator._experiments.types import RunContext
from chem_operator.sampling import Choice, Constant, Grid, LogUniform, Normal, Uniform


def _load_exporter():
    script_path = Path(__file__).resolve().parent.parent / "paper" / "export_model_tables.py"
    assert script_path.is_file(), f"Missing {script_path}"
    spec = importlib.util.spec_from_file_location("export_model_tables", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_run(
    root: Path,
    *,
    problem_id: str,
    model_id: str,
    run_id: str,
    protocol: str,
    seeds: tuple[int, ...],
    tune_epochs: int,
    final_epochs: int,
    executed_epochs: tuple[int, ...],
    rel_l2: tuple[float, ...],
    norm_rel_l2: tuple[float, ...] | None = None,
    prep_seconds: float = 0.0,
    tune_seconds: float = 10.0,
    train_seconds: float = 20.0,
    inf_seconds: float = 0.05,
    params: int = 1024,
    best_config: dict | None = None,
) -> Path:
    parent_ctx = RunContext.create(root, problem=problem_id, model=model_id, run_id=run_id, seed=seeds[0])
    parent_store = ArtifactStore(parent_ctx)
    cfg = dict(best_config or {"width": 64, "epochs": final_epochs})

    def _manifest_for(ctx: RunContext, *, is_parent: bool) -> dict:
        m = build_manifest(
            ctx,
            problem_id=problem_id,
            model_id=model_id,
            benchmark_protocol_id=protocol,
            dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
            fields=("velocity",),
            channels=("velocity",),
            units={"velocity": "m/s"},
            coordinates=("t", "r"),
            selected_test_case_ids=(0,),
            parameter_count=params,
            tuning_budget={"samples": 5, "epochs": tune_epochs},
            project_root=root,
            timings={
                "data_generation_seconds": 100.0,
                "preprocessing_seconds": prep_seconds,
                "tuning_seconds": tune_seconds,
                "final_training_seconds": train_seconds * (len(seeds) if is_parent and len(seeds) > 1 else 1),
                "inference_seconds": inf_seconds * (len(seeds) if is_parent and len(seeds) > 1 else 1),
            },
            status="completed",
        )
        m["completed_at"] = "2026-01-01T00:00:00+00:00"
        if is_parent and len(seeds) > 1:
            m["seeds"] = list(seeds)
        return m

    parent_store.write_manifest(_manifest_for(parent_ctx, is_parent=True))
    parent_store.write_best_config(cfg)
    parent_store.write_tuning_trials(())

    if len(seeds) == 1:
        history = tuple(MetricEvent(ep, "val", "relative_l2", 0.1 / ep) for ep in range(1, executed_epochs[0] + 1))
        parent_store.write_history(history)
        metrics = {"relative_l2": rel_l2[0]}
        if norm_rel_l2 is not None:
            metrics["normalized_relative_l2"] = norm_rel_l2[0]
        parent_store.write_metrics(metrics)
        parent_store.write_reconstructions(case_ids=np.array([0]))
        parent_store.write_torch_checkpoint({"w": 1})
    else:
        for seed, n_ep, rl2, idx in zip(seeds, executed_epochs, rel_l2, range(len(seeds))):
            child_ctx = parent_ctx.seed_child(seed)
            child_store = ArtifactStore(child_ctx)
            child_store.write_manifest(_manifest_for(child_ctx, is_parent=False))
            child_store.write_best_config(dict(cfg, seed=seed))
            child_store.write_tuning_trials(())
            history = tuple(MetricEvent(ep, "val", "relative_l2", 0.1 / ep) for ep in range(1, n_ep + 1))
            child_store.write_history(history)
            metrics = {"relative_l2": rl2}
            if norm_rel_l2 is not None:
                metrics["normalized_relative_l2"] = norm_rel_l2[idx]
            child_store.write_metrics(metrics)
            child_store.write_reconstructions(case_ids=np.array([0]))
            child_store.write_torch_checkpoint({"w": 1})
    return parent_ctx.paths.run_dir


def test_export_tables_disambiguates_tasks_separates_epochs_and_filters_exploratory(
    tmp_path: Path,
) -> None:
    mod = _load_exporter()
    runs_root = tmp_path / "runs"

    # Two transient-pipe FNO runs on distinct tasks (rollout vs operator_cartesian)
    _write_run(
        runs_root,
        problem_id="pipe_flow_transient",
        model_id="rollout_fno",
        run_id="r_rollout",
        protocol="rollout-one-step-v1",
        seeds=(1, 2, 3),
        tune_epochs=10,
        final_epochs=20,
        executed_epochs=(20, 20, 20),
        rel_l2=(0.011, 0.012, 0.013),
        norm_rel_l2=(0.010, 0.011, 0.012),
        prep_seconds=1.5,
        inf_seconds=0.25,
    )
    _write_run(
        runs_root,
        problem_id="pipe_flow_transient",
        model_id="field_fno",
        run_id="r_field",
        protocol="operator-cartesian-v1",
        seeds=(1, 2, 3),
        tune_epochs=10,
        final_epochs=20,
        executed_epochs=(18, 20, 20),
        rel_l2=(0.038, 0.039, 0.037),
        norm_rel_l2=(0.035, 0.036, 0.034),
        prep_seconds=0.5,
        inf_seconds=0.0045,
    )
    # Single-seed exploratory TFNO run should move to model_configs_exploratory.tex
    _write_run(
        runs_root,
        problem_id="q2d_cmr",
        model_id="tfno",
        run_id="r_exploratory",
        protocol="operator-cartesian-v1",
        seeds=(42,),
        tune_epochs=30,
        final_epochs=100,
        executed_epochs=(100,),
        rel_l2=(0.02,),
    )

    out_dir = tmp_path / "tables"
    written = mod.export_tables(
        runs_root,
        out_dir,
        sampled_spaces={
            "pipe_flow": {
                "radius": Uniform(1e-3, 2e-3),
                "viscosity": LogUniform(1e-4, 1e-2),
                "density": Constant(1000.0),
                "re_mode": Choice(("a", "b")),
                "mesh": Grid((16, 32)),
                "noise": Normal(0.0, 0.1, clip=(-0.3, 0.3)),
            }
        },
        sampled_units={"pipe_flow": {"radius": "m", "viscosity": "Pa s", "density": "kg/m^3"}},
        search_spaces=[
            ("cstr_non_isothermal", "operator_cartesian", "pod_deeponet", {"latent_width": 0, "width": [512, 1024]})
        ],
    )

    stats = written["stats.tex"].read_text(encoding="utf-8")
    assert "Task" in stats
    assert "rollout" in stats
    assert r"operator\_cartesian" in stats
    assert "tfno" not in stats  # Filtered out of primary stats table
    assert r"\toprule" in stats and r"\midrule" in stats and r"\bottomrule" in stats

    epochs = written["epochs.tex"].read_text(encoding="utf-8")
    assert r"$E_{\mathrm{tune}}$" in epochs
    assert r"$E_{\mathrm{train}}$ (exec.)" in epochs
    assert "18--20" in epochs  # Captures early stopping across seeds separately from E_tune=10

    exploratory = written["model_configs_exploratory.tex"].read_text(encoding="utf-8")
    assert "tfno" in exploratory

    search_tex = written["search_space.tex"].read_text(encoding="utf-8")
    assert r"auto (POD rank at $\tau_{\mathrm{POD}}=99.9\%$)" in search_tex

    sampled_tex = written["data_generation/sampled/pipe_flow.tex"].read_text(encoding="utf-8")
    assert r"\toprule" in sampled_tex and r"\midrule" in sampled_tex and r"\bottomrule" in sampled_tex
    assert "|" not in sampled_tex  # Strictly booktabs, zero vertical lines

    # CLI entrypoint smoke test
    cli_out = tmp_path / "cli_tables"
    cli_written = mod.main(["--runs-root", str(runs_root), "--output-dir", str(cli_out)])
    assert (cli_out / "stats.tex").is_file()
    assert "epochs.tex" in cli_written
