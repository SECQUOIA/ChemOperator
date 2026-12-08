"""Regression tests for paper/export_model_tables.py (Issue #46)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest

from chem_operator._experiments.artifacts import ArtifactStore, build_manifest
from chem_operator._experiments.metrics import MetricEvent
from chem_operator._experiments.types import RunContext
from chem_operator.sampling import Choice, Constant, Grid, LogUniform, Normal, Uniform


def _load_exporter():
    script = Path(__file__).resolve().parents[1] / "paper" / "export_model_tables.py"
    spec = importlib.util.spec_from_file_location("export_model_tables", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_run(
    runs_root: Path,
    *,
    problem_id: str,
    model_id: str,
    run_id: str,
    protocol: str,
    seeds: tuple[int, ...],
    tune_epochs: int | None,
    final_epochs_cfg: int,
    executed_epochs: int,
    rel_l2: float,
    norm_rel_l2: float,
    params: int,
    t_data: float,
    t_prep: float,
    t_tune: float,
    t_train: float | None,
    t_inf: float | None,
    completed_at: str = "2026-01-01T00:00:00+00:00",
    extra_config: dict[str, Any] | None = None,
    extra_provenance: dict[str, Any] | None = None,
    extra_eval_metadata: dict[str, Any] | None = None,
    explicit_executed_epochs: int | None = None,
    history_epochs: tuple[int, ...] | None = None,
    status: str = "completed",
) -> Path:
    def _populate_member(
        ctx: RunContext, seed_val: int, ep_count: int, l2_val: float
    ) -> None:
        store = ArtifactStore(ctx)
        manifest = build_manifest(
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
            tuning_budget={"samples": 5, "epochs": tune_epochs} if tune_epochs is not None else {},
            project_root=runs_root,
            timings={
                "data_generation_seconds": t_data,
                "preprocessing_seconds": t_prep,
                "tuning_seconds": t_tune,
                "final_training_seconds": t_train,
                "inference_seconds": t_inf,
            },
            status=status,
        )
        manifest["completed_at"] = completed_at
        if extra_eval_metadata:
            manifest["evaluation_metadata"] = dict(extra_eval_metadata)
        if explicit_executed_epochs is not None:
            manifest["training_metadata"] = {"executed_epochs": explicit_executed_epochs}
        store.write_manifest(manifest)
        cfg = {"epochs": final_epochs_cfg, "seed": seed_val, **(extra_config or {})}
        store.write_best_config(cfg)
        epochs_to_log = history_epochs if history_epochs is not None else tuple(range(1, ep_count + 1))
        if any(ep <= 0 for ep in epochs_to_log):
            # Simulate legacy history.csv containing an epoch-0 initial evaluation
            rows = ["epoch,split,metric,value"]
            for ep in epochs_to_log:
                rows.append(f"{ep},val,relative_l2,{max(l2_val, 0.5 / max(ep, 1))}")
            store.paths.history.write_text("\n".join(rows) + "\n", encoding="utf-8")
        else:
            history = tuple(
                MetricEvent(ep, "val", "relative_l2", max(l2_val, 0.5 / max(ep, 1)))
                for ep in epochs_to_log
            )
            store.write_history(history)
        store.write_metrics({"relative_l2": l2_val, "normalized_relative_l2": norm_rel_l2})
        store.write_tuning_trials(())
        store.write_reconstructions(case_ids=np.array([0]), prediction=np.zeros((1, 2)))
        store.write_torch_checkpoint({"state_dict": {}})

    parent_ctx = RunContext.create(
        runs_root,
        problem=problem_id,
        model=model_id,
        run_id=run_id,
        seed=seeds[0],
        provenance=dict(extra_provenance or {}),
    )
    if len(seeds) == 1:
        _populate_member(parent_ctx, seeds[0], executed_epochs, rel_l2)
        return parent_ctx.paths.run_dir

    parent_store = ArtifactStore(parent_ctx)
    parent_manifest = build_manifest(
        parent_ctx,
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
        tuning_budget={"samples": 5, "epochs": tune_epochs} if tune_epochs is not None else {},
        project_root=runs_root,
        timings={
            "data_generation_seconds": t_data,
            "preprocessing_seconds": t_prep,
            "tuning_seconds": t_tune,
            "final_training_seconds": (t_train * len(seeds)) if t_train is not None else None,
            "inference_seconds": (t_inf * len(seeds)) if t_inf is not None else None,
        },
        status=status,
    )
    parent_manifest["completed_at"] = completed_at
    parent_manifest["seeds"] = list(seeds)
    if extra_eval_metadata:
        parent_manifest["evaluation_metadata"] = dict(extra_eval_metadata)
    parent_store.write_manifest(parent_manifest)
    parent_store.write_best_config({"epochs": final_epochs_cfg, **(extra_config or {})})
    parent_store.write_tuning_trials(())
    for idx, seed_val in enumerate(seeds):
        _populate_member(
            parent_ctx.seed_child(seed_val),
            seed_val,
            executed_epochs,
            rel_l2 + idx * 0.001,
        )
    return parent_ctx.paths.run_dir


def test_escape_latex_single_pass_and_search_space_formatting() -> None:
    exporter = _load_exporter()
    # Single-pass escaping must not turn "\" into "\textbackslash\{\}"
    assert exporter.escape_latex(r"a\b_{c}%$&~^#") == (
        r"a\textbackslash{}b\_\{c\}\%\$\&\textasciitilde{}\textasciicircum{}\#"
    )
    # format_search_space_value handles scalar, string, bool guard, lists, Choice, Grid, Ray domains
    assert r"\tau_{\mathrm{POD}}=99.9\%" in exporter.format_search_space_value("latent_width", 0)
    assert r"\tau_{\mathrm{POD}}=99.9\%" in exporter.format_search_space_value("latent_width", "0")
    assert exporter.format_search_space_value("latent_width", False) == "False"
    assert r"\tau_{\mathrm{POD}}=99.9\%" in exporter.format_search_space_value(
        "latent_width", [0, 32]
    )
    assert r"\tau_{\mathrm{POD}}=99.9\%" in exporter.format_search_space_value(
        "latent_width", Choice((0, 32))
    )
    assert r"\tau_{\mathrm{POD}}=99.9\%" in exporter.format_search_space_value(
        "latent_width", Grid((0, 64))
    )
    assert r"\tau_{\mathrm{POD}}=99.9\%" in exporter.format_search_space_value(
        "latent_width", SimpleNamespace(categories=[0, 16])
    )
    assert exporter.format_search_space_value(
        "learning_rate", SimpleNamespace(lower=1e-4, upper=1e-2)
    ) == r"$[1.00 \times 10^{-4}, 0.01]$"


def test_primary_eligibility_smoke_filtering_task_separation_and_epochs(
    tmp_path: Path,
) -> None:
    exporter = _load_exporter()
    runs_root = tmp_path / "runs"

    # 1. Older 3-seed primary rollout FNO
    _write_run(
        runs_root,
        problem_id="pipe_flow_transient",
        model_id="rollout_fno",
        run_id="20260101_primary",
        protocol="rollout-v1",
        seeds=(1, 2, 3),
        tune_epochs=10,
        final_epochs_cfg=20,
        executed_epochs=20,
        rel_l2=0.0114,
        norm_rel_l2=0.0112,
        params=63537,
        t_data=1.3,
        t_prep=0.2,
        t_tune=4496.0,
        t_train=1207.0,
        t_inf=10.0,  # total over 100 test cases -> 0.1 s/case
        completed_at="2026-01-01T00:00:00+00:00",
    )
    # 2. Newer 1-seed exploratory run for SAME model must NOT hide the 3-seed primary run!
    _write_run(
        runs_root,
        problem_id="pipe_flow_transient",
        model_id="rollout_fno",
        run_id="20260201_exploratory",
        protocol="rollout-v1",
        seeds=(1,),
        tune_epochs=10,
        final_epochs_cfg=20,
        executed_epochs=5,
        rel_l2=0.5,
        norm_rel_l2=0.5,
        params=100,
        t_data=1.3,
        t_prep=0.0,
        t_tune=10.0,
        t_train=5.0,
        t_inf=0.5,
        completed_at="2026-02-01T00:00:00+00:00",
    )
    # 3. Newer --max-cases smoke run for SAME model must be excluded completely
    _write_run(
        runs_root,
        problem_id="pipe_flow_transient",
        model_id="rollout_fno",
        run_id="20260301_smoke",
        protocol="rollout-v1",
        seeds=(1, 2, 3),
        tune_epochs=1,
        final_epochs_cfg=2,
        executed_epochs=2,
        rel_l2=0.99,
        norm_rel_l2=0.99,
        params=10,
        t_data=0.1,
        t_prep=0.0,
        t_tune=1.0,
        t_train=1.0,
        t_inf=0.1,
        completed_at="2026-03-01T00:00:00+00:00",
        extra_provenance={"max_cases": 4},
    )
    # 4. Field FNO under SAME model_dir with distinct protocol must NOT collide with rollout!
    _write_run(
        runs_root,
        problem_id="pipe_flow_transient",
        model_id="rollout_fno",
        run_id="20260102_field_variant",
        protocol="operator-cartesian-v1",
        seeds=(1, 2, 3),
        tune_epochs=10,
        final_epochs_cfg=20,
        executed_epochs=20,
        rel_l2=0.0384,
        norm_rel_l2=0.0381,
        params=67513,
        t_data=1.3,
        t_prep=0.1,
        t_tune=248.0,
        t_train=49.6,
        t_inf=0.457,
        completed_at="2026-01-02T00:00:00+00:00",
    )
    # 5. Sparse history + missing timings + physics variant via config + failed run
    _write_run(
        runs_root,
        problem_id="pfr_heat",
        model_id="fno_custom",
        run_id="20260103_sparse",
        protocol="operator-cartesian-v1",
        seeds=(1, 2),
        tune_epochs=None,
        final_epochs_cfg=70,
        executed_epochs=30,
        rel_l2=0.003,
        norm_rel_l2=0.002,
        params=725041,
        t_data=994.0,
        t_prep=1.0,
        t_tune=100.0,
        t_train=None,
        t_inf=None,
        extra_config={"lambda_f": 0.01, "latent_width": 0},
        history_epochs=(10, 20, 30),
    )
    _write_run(
        runs_root,
        problem_id="pfr_heat",
        model_id="failed_model",
        run_id="20260104_failed",
        protocol="operator-cartesian-v1",
        seeds=(1,),
        tune_epochs=60,
        final_epochs_cfg=120,
        executed_epochs=1,
        rel_l2=1.0,
        norm_rel_l2=1.0,
        params=10,
        t_data=1.0,
        t_prep=0.0,
        t_tune=1.0,
        t_train=1.0,
        t_inf=0.1,
        status="failed",
    )

    # Create a real HDF5 test split so --datasets-root supplies T_ref and test_case_count!
    ds_root = tmp_path / "datasets" / "pipe_flow_transient"
    ds_root.mkdir(parents=True)
    with h5py.File(ds_root / "pipe_flow_transient_test.h5", "w") as h5:
        cases_grp = h5.create_group("cases")
        for idx in range(100):
            c = cases_grp.create_group(f"case_{idx:04d}")
            c.attrs["metadata"] = json.dumps({"wall_time": 1.0})  # 1.0 s/case > 0.1 s/case

    out_dir = tmp_path / "tables"
    # Pre-create stale exploratory file to test cleanup when --include-exploratory is used
    out_dir.mkdir(parents=True)
    (out_dir / "model_configs_exploratory.tex").write_text("stale", encoding="utf-8")

    written = exporter.export_tables(
        runs_root,
        out_dir,
        datasets_root=tmp_path / "datasets",
    )
    stats_tex = written["stats.tex"].read_text(encoding="utf-8")
    assert r"\toprule" in stats_tex and r"\bottomrule" in stats_tex
    assert "rollout" in stats_tex and r"operator\_cartesian" in stats_tex
    assert "63,537" in stats_tex and "67,513" in stats_tex
    assert "20260301_smoke" not in stats_tex
    assert "failed_model" not in stats_tex
    # Scientific notation renders with \times 10^{...}, never raw e-02
    assert r"\times 10^{-2}" in stats_tex
    assert "e-02" not in stats_tex
    # Physics variant inferred from lambda_f > 0, and missing timings render as "--" (never fabricated sums)
    assert "operator\\_cartesian (physics)" in stats_tex
    pfr_stats_line = next(line for line in stats_tex.splitlines() if "pfr\\_heat" in line)
    assert " & -- & -- \\\\" in pfr_stats_line
    assert "100.0" not in pfr_stats_line

    train_tex = written["T_tune_T_train_s.tex"].read_text(encoding="utf-8")
    pfr_train_line = next(line for line in train_tex.splitlines() if "pfr\\_heat" in line)
    assert " & -- & -- \\\\" in pfr_train_line
    assert "101.0" not in pfr_train_line

    epochs_tex = written["epochs.tex"].read_text(encoding="utf-8")
    # Sparse history (10, 20, 30) reports terminal positive epoch 30, NOT count 3!
    assert " & 30 & 70 " in epochs_tex

    # Break-even table has numeric T_ref (1.00), per-case T_inf (0.1), and break-even N*!
    breakeven_tex = written["breakeven_evaluations.tex"].read_text(encoding="utf-8")
    # Offline = 1.3 + 0.2 + 4496.0 + 1207.0 = 5704.5; N* = 5704.5 / (1.0 - 0.1) = 6,338.3
    assert "6,338.3" in breakeven_tex
    # Missing training/inference timings must emit "--" for T_offline and N* (never 1,095.0)
    pfr_be_line = next(line for line in breakeven_tex.splitlines() if "pfr\\_heat" in line)
    assert "1,095.0" not in pfr_be_line
    assert " & -- & -- & -- & -- \\\\" in pfr_be_line

    # Reconcile epoch defaults distinguishes configured override vs early stopping
    all_runs = exporter.discover_completed_runs(runs_root, latest_only=False)
    primary, exploratory = exporter.partition_primary_and_exploratory(all_runs)
    assert any(s.run_id == "20260101_primary" for s in primary)
    assert any(s.run_id == "20260201_exploratory" for s in exploratory)
    notes = exporter.reconcile_epoch_defaults(primary)
    assert any("configured E_train=70 differs from common.py default 120" in n for n in notes)
    assert any("early stopping triggered (executed E_train=30 < configured 70)" in n for n in notes)

    # With --include-exploratory, stale model_configs_exploratory.tex is removed cleanly
    exporter.export_tables(runs_root, out_dir, include_exploratory=True)
    assert not (out_dir / "model_configs_exploratory.tex").exists()


def test_export_tables_sampled_parameter_and_search_space_rendering(
    tmp_path: Path,
) -> None:
    exporter = _load_exporter()
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    out_dir = tmp_path / "tables"

    written = exporter.export_tables(
        runs_root,
        out_dir,
        sampled_spaces={
            "toy_problem": {
                "a": Constant(1.0),
                "b": Uniform(1.0, 2.0),
                "c": LogUniform(1e-3, 1.0),
                "d": Normal(0.0, 1.0, clip=(-2.0, 2.0)),
                "e": Choice((1, 2)),
                "f": Grid((3, 4)),
            }
        },
        sampled_units={"toy_problem": {"a": "K"}},
        search_spaces=[
            (
                "pfr_heat",
                "operator_cartesian (physics)",
                "pod_deeponet_fno_physics",
                {"latent_width": 0, "activation": Choice(("gelu", "tanh"))},
            )
        ],
    )
    assert (out_dir / "search_space.tex").is_file()
    search_tex = (out_dir / "search_space.tex").read_text(encoding="utf-8")
    assert r"\toprule" in search_tex and r"\bottomrule" in search_tex
    assert r"auto (POD rank at $\tau_{\mathrm{POD}}=99.9\%$)" in search_tex
    assert "search_space.tex" in written

    sampled_tex = (out_dir / "data_generation" / "sampled" / "toy_problem.tex").read_text(
        encoding="utf-8"
    )
    assert r"\toprule" in sampled_tex and r"\bottomrule" in sampled_tex
    assert "|c|" not in sampled_tex and "|l|" not in sampled_tex
    assert "Log-uniform" in sampled_tex and "clipped" in sampled_tex and "Grid" in sampled_tex

    # CLI runs cleanly even when experiments package is blocked in library test suite
    cli_out = tmp_path / "cli_out"
    cli_written = exporter.main(
        ["--runs-root", str(runs_root), "--output-dir", str(cli_out)]
    )
    assert (cli_out / "stats.tex").is_file()
    assert "stats.tex" in cli_written


def test_missing_timings_exploratory_threshold_and_dataset_precedence(
    tmp_path: Path,
) -> None:
    exporter = _load_exporter()

    # 1. Exploratory-only tree: default min_seeds=2 excludes single-seed runs from primary!
    solo_runs = tmp_path / "solo_runs"
    _write_run(
        solo_runs,
        problem_id="q2d_cmr",
        model_id="tfno",
        run_id="solo_01",
        protocol="operator-cartesian-v1",
        seeds=(1,),
        tune_epochs=30,
        final_epochs_cfg=60,
        executed_epochs=45,
        explicit_executed_epochs=45,
        rel_l2=0.02,
        norm_rel_l2=0.02,
        params=50000,
        t_data=100.0,
        t_prep=1.0,
        t_tune=50.0,
        t_train=None,  # Missing training time even though t_ref and t_inf are available!
        t_inf=10.0,
        extra_eval_metadata={"test_case_count": 10},  # Saved count = 10 -> 1.0 s/case
    )
    discovered = exporter.discover_completed_runs(solo_runs, latest_only=False)
    primary, exploratory = exporter.partition_primary_and_exploratory(discovered)
    assert primary == []
    assert len(exploratory) == 1
    assert exploratory[0].executed_epochs_min == 45
    assert exploratory[0].executed_epochs_max == 45
    assert exploratory[0].tune_plus_train_seconds is None
    assert exploratory[0].offline_seconds is None

    # Explicit min_seeds=1 includes it, and saved test_case_count=10 overrides 100-case dataset!
    ds_root = tmp_path / "datasets"
    (ds_root / "q2d_cmr").mkdir(parents=True)
    with h5py.File(ds_root / "q2d_cmr" / "q2d_cmr_test.h5", "w") as h5:
        grp = h5.create_group("cases")
        for i in range(100):
            c = grp.create_group(f"case_{i:04d}")
            c.attrs["metadata"] = json.dumps({"wall_time": 5.0})
    # Sweep files must be ignored (not trigger duplicate error or overwrite!)
    (ds_root / "q2d_cmr" / "sweeps").mkdir()
    with h5py.File(ds_root / "q2d_cmr" / "sweeps" / "q2d_cmr_test.h5", "w") as h5:
        c = h5.create_group("cases").create_group("case_0000")
        c.attrs["metadata"] = json.dumps({"wall_time": 999.0})
    with h5py.File(ds_root / "q2d_cmr" / "q2d_cmr_32_16_test.h5", "w") as h5:
        c = h5.create_group("cases").create_group("case_0000")
        c.attrs["metadata"] = json.dumps({"wall_time": 888.0})

    out_dir = tmp_path / "solo_tables"
    written = exporter.export_tables(
        solo_runs, out_dir, datasets_root=ds_root, min_seeds=1
    )
    be_tex = written["breakeven_evaluations.tex"].read_text(encoding="utf-8")
    # Saved test_case_count=10 -> T_inf = 10.0 / 10 = 1.00 s/case (NOT 0.1!), T_ref = 5.00,
    # and because t_train=None, T_offline and N* MUST render "--"!
    assert " & -- & 5.00 & 1.00 & -- \\\\" in be_tex

    # Duplicate non-sweep dataset stems with different contents raise ValueError!
    (ds_root / "dup").mkdir()
    with h5py.File(ds_root / "dup" / "q2d_cmr_test.h5", "w") as h5:
        c = h5.create_group("cases").create_group("case_0000")
        c.attrs["metadata"] = json.dumps({"wall_time": 2.0})
    with pytest.raises(ValueError, match="Ambiguous duplicate test split"):
        exporter.load_dataset_reference_stats(ds_root)

    # 2. Scientific notation & NaN/Inf guards + null protocol + partial-seed early stopping
    assert exporter._fmt_seconds(4.57e-5) == r"$4.57 \times 10^{-5}$"
    assert exporter._fmt_seconds(float("nan")) == "--"
    assert exporter._fmt_sci_number(float("inf")) == "--"
    assert r"1.00 \times 10^{-8}" in exporter.format_search_space_value(
        "weight_decay", LogUniform(1e-8, 1e-4)
    )
    task, _ = exporter.infer_task_and_variant(
        {"benchmark_protocol_id": None, "model_id": "fno"}
    )
    assert task == "operator_cartesian"
    partial_es = exporter.RunSummary(
        problem_id="pfr_heat",
        task="operator_cartesian",
        variant="standard",
        model_id="fno",
        run_id="r1",
        run_dir=tmp_path,
        seed_count=2,
        seeds=(1, 2),
        tune_epochs=60,
        configured_final_epochs=120,
        executed_epochs_min=40,
        executed_epochs_max=120,
        parameter_count=10,
        relative_l2=None,
        normalized_relative_l2=None,
        data_generation_seconds=1.0,
        preprocessing_seconds=0.0,
        tuning_seconds=1.0,
        final_training_seconds=exporter._summarize_values([1.0, 1.0]),
        inference_seconds=exporter._summarize_values([0.1, 0.1]),
        best_config={},
    )
    notes = exporter.reconcile_epoch_defaults([partial_es], epoch_defaults={"pfr_heat": (60, 120)})
    assert any("early stopping triggered (executed E_train=40--120 < configured 120)" in n for n in notes)
