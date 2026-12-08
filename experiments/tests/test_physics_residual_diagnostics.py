"""Tests for shared physics residual diagnostics, comparison tables, and matched plots (#49)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from chem_operator.experiments import (
    ArtifactStore,
    MetricEvent,
    RunContext,
    RunPaths,
    build_manifest,
)
from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.normalization import ZScoreNormalizer
from experiments.pfr_heat import deeponet_fno as pfr_don_fno
from experiments.pfr_heat import fno as pfr_fno
from experiments.pfr_heat import plot as pfr_plot
from experiments.pfr_heat.common import (
    CoupledPFRHeatDataset,
    fit_training_normalizers,
    raw_dataset as pfr_raw_dataset,
)
from experiments.pfr_heat.dataset_generator import PFRHeatSim
from experiments.physics_comparison import (
    audit_physics_benchmark_coverage,
    export_physics_comparison,
    verify_matched_runs,
)
from experiments.pipe_flow import fno as steady_fno
from experiments.pipe_flow import physics_deeponet as steady_don
from experiments.pipe_flow.dataset_generator import HagenPoiseuillePipeFlowSim
from experiments.pipe_flow.physics_data import (
    PhysicsPipeDataset,
    PipeCases,
    fit_physics_normalization,
    load_physics_split,
    raw_split,
    steady_pipe_shared_residuals,
)
from experiments.pipe_flow_transient import common as tr_common
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)


def test_steady_pipe_shared_residuals_and_evaluators(tmp_path: Path) -> None:
    """Steady pipe FNO and DeepONet share one discrete stencil and report reference baselines."""
    sim = HagenPoiseuillePipeFlowSim()
    records = [
        sim.run_case(
            sim.make_case(
                {
                    "radius": r_val,
                    "length": 0.5,
                    "pressure_drop": dp,
                    "dynamic_viscosity": 1.0e-3,
                    "density": 1000.0,
                    "n_radial_points": 16,
                }
            )
        )
        for r_val, dp in ((1.0e-3, 50.0), (1.5e-3, 80.0), (2.0e-3, 60.0))
    ]
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split("train", records, overwrite=True)
    gen.save_split("test", records, overwrite=True)

    train_data = load_physics_split(tmp_path, "train", None)
    stats = fit_physics_normalization(train_data)
    exact = steady_pipe_shared_residuals(
        train_data.target,
        train_data.coordinates,
        train_data.radius,
        train_data.viscosity,
        train_data.pressure_gradient,
    )
    # Quadratic Hagen-Poiseuille solution is exact under 2nd-order centered FD
    assert float(exact["shared_pde_residual_mse"]) < 1.0e-9
    assert float(exact["shared_bc_residual_mse"]) < 1.0e-9

    perturbed = steady_pipe_shared_residuals(
        train_data.target * 1.15 + 0.01,
        train_data.coordinates,
        train_data.radius,
        train_data.viscosity,
        train_data.pressure_gradient,
    )
    assert float(perturbed["shared_pde_residual_mse"]) > 1.0e-3
    assert float(perturbed["shared_bc_residual_mse"]) > 1.0e-3

    # FNO metrics helper and PhysicsNeMo DeepONet evaluate_run share the identical stencil
    ctx = RunContext(
        paths=RunPaths(tmp_path / "steady_eval"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    class _ZeroFNO(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)

    reader_fno = raw_split(tmp_path, "test")
    try:
        fno_ds = steady_fno.PipeFNODataset(PipeCases(reader_fno), stats)
        fno_trainer = SimpleNamespace(
            model=_ZeroFNO(),
            config={"batch_size": 2},
            evaluate_losses=lambda *_a: {"pde_loss": 0.25, "boundary_loss": 0.1},
        )
        fno_metrics = steady_fno.steady_pipe_fno_physics_metrics(
            fno_trainer, fno_ds, ctx, stats
        )
    finally:
        reader_fno.close()

    class _ZeroDON(nn.Module):
        def forward(self, branch: torch.Tensor, coords: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
            del branch, radius
            return torch.zeros(coords.shape[0], coords.shape[1], 1, dtype=coords.dtype, device=coords.device)

    reader_don = raw_split(tmp_path, "test")
    try:
        don_ds = PhysicsPipeDataset(PipeCases(reader_don), stats)
        don_trainer = SimpleNamespace(
            model=_ZeroDON(),
            config={"batch_size": 2},
            evaluate_losses=lambda *_a: {"physics_loss": 0.3},
        )
        don_out = steady_don.evaluate_run(don_trainer, don_ds, ctx, stats, cases=1)
    finally:
        reader_don.close()

    assert fno_metrics["shared_pde_residual_mse"] == pytest.approx(
        don_out.metrics["shared_pde_residual_mse"], rel=1.0e-5
    )
    assert fno_metrics["shared_bc_residual_mse"] == pytest.approx(
        don_out.metrics["shared_bc_residual_mse"], rel=1.0e-5
    )
    assert fno_metrics["reference_shared_pde_residual_mse"] < 1.0e-9
    assert don_out.metrics["reference_shared_pde_residual_mse"] < 1.0e-9


def test_transient_pipe_shared_residuals_field_and_rollout_separation(tmp_path: Path) -> None:
    """Transient pipe field and rollout evaluators share one stencil and separate TF vs recursive residuals."""
    sim = TransientHagenPoiseuillePipeFlowSim(series_terms=25)
    records = []
    for r_val, dp in ((1.0e-3, 50.0), (1.3e-3, 70.0), (1.1e-3, 45.0)):
        case_params = {
            "radius": r_val,
            "length": 0.2,
            "pressure_drop": dp,
            "dynamic_viscosity": 1.0e-3,
            "density": 1000.0,
            "n_time_points": 16,
            "n_radial_points": 16,
            "max_fourier_number": 0.5,
        }
        rec = sim.run_case(sim.make_case(case_params))
        rec.metadata["params"] = dict(case_params)
        records.append(rec)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split("train", records, overwrite=True)
    gen.save_split("test", records, overwrite=True)

    # 1. Analytical reference baseline on the shared centered-time stencil
    ref_baseline = tr_common.evaluate_transient_pipe_reference_residuals(tmp_path, "test")
    assert ref_baseline["reference_shared_pde_residual_mse"] >= 0.0
    assert ref_baseline["reference_shared_pde_residual_mse"] < 5.0e-2
    assert ref_baseline["reference_shared_bc_residual_mse"] < 1.0e-4

    # 2. Parity with field_physics_losses + physics_metrics logging
    field_norm = tr_common.fit_normalizer(tmp_path)
    ctx = RunContext(
        paths=RunPaths(tmp_path / "tr_eval"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    class _ZeroFieldModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], 1, x.shape[-2], x.shape[-1], dtype=x.dtype, device=x.device)

    with tr_common.open_field_split(tmp_path, "test", field_norm, cache=True) as field_ds:
        sample = field_ds[0]
        spacing = tr_common.adapter_radial_spacing(field_ds)
        informer = tr_common.make_physics_informer(
            "TransientHagenPoiseuille", spacing, torch.device("cpu")
        )
        batch = {
            "t": sample["t"].unsqueeze(0),
            "r": sample["r"].unsqueeze(0),
            "physics_constants": sample["physics_constants"].unsqueeze(0),
            "physicsnemo_pde": [sample["physicsnemo_pde"]],
        }
        pred_norm = sample["y"].unsqueeze(0)
        f_pde, f_bc = tr_common.field_physics_losses(
            pred_norm,
            batch,
            field_norm,
            informer,
            pde_name="TransientHagenPoiseuille",
            radial_spacing=spacing,
        )
        shared = tr_common.transient_pipe_shared_residuals(
            field_norm.denormalize(pred_norm[:, 0], "velocity"),
            batch["t"],
            batch["r"],
            batch["physics_constants"],
            informer,
            radial_spacing=spacing,
        )
        assert float(f_pde) == pytest.approx(float(shared["shared_pde_residual_mse"]), rel=1.0e-6)
        assert float(f_bc) == pytest.approx(float(shared["shared_bc_residual_mse"]), rel=1.0e-6)

        field_trainer = SimpleNamespace(
            model=_ZeroFieldModel(),
            config={"batch_size": 2},
            checkpoint_metadata={"normalizer": field_norm.state_dict()},
            evaluate_losses=lambda *_a: {"physics_loss": 0.4, "constraint_loss": 0.2},
        )
        f_metrics = tr_common.physics_metrics(field_trainer, field_ds, ctx)
        assert f_metrics["physics_loss"] == 0.4
        assert f_metrics["shared_pde_residual_mse"] > 0.0
        assert f_metrics["reference_shared_pde_residual_mse"] == pytest.approx(
            ref_baseline["reference_shared_pde_residual_mse"], rel=1.0e-5
        )

    # 3. Rollout evaluation separates teacher-forced vs recursive shared-stencil + reference baseline
    roll_norm = tr_common.fit_rollout_normalizer(tmp_path)

    class _RolloutStub(nn.Module):
        def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            nr = x.shape[-1]
            return 0.9 * branch[:, :nr] + 0.05 * (1.0 - x * x)

    with tr_common.open_rollout_split(tmp_path, "test", roll_norm, n_radial=16, cache=True) as roll_ds:
        # Case A: data-only rollout trainer without physics_loss in diagnostics still logs TF + recursive + ref!
        data_only_trainer = SimpleNamespace(
            model=_RolloutStub(),
            config={"batch_size": 4, "target": "state"},
            evaluate_losses=lambda *_a: {"data_loss": 0.1},
        )
        out_data = tr_common.evaluate_rollout_run(
            data_only_trainer, roll_ds, ctx, roll_norm, tmp_path, n_radial=16, cases=1
        )
        assert out_data.metrics["teacher_forced_physics_loss"] > 0.0
        assert out_data.metrics["teacher_forced_constraint_loss"] >= 0.0
        assert out_data.metrics["recursive_shared_pde_residual_mse"] > 0.0
        assert out_data.metrics["recursive_shared_bc_residual_mse"] >= 0.0
        assert out_data.metrics["reference_shared_pde_residual_mse"] == pytest.approx(
            ref_baseline["reference_shared_pde_residual_mse"], rel=1.0e-5
        )
        # Teacher-forced backward-stencil residual and recursive centered-stencil residual are distinct!
        assert out_data.metrics["teacher_forced_physics_loss"] != pytest.approx(
            out_data.metrics["recursive_shared_pde_residual_mse"], rel=1.0e-3
        )

        # Case B: physics rollout trainer preserves physics_loss AND mirrors teacher_forced_physics_loss
        phys_trainer = SimpleNamespace(
            model=_RolloutStub(),
            config={"batch_size": 4, "target": "state"},
            evaluate_losses=lambda *_a: {
                "data_loss": 0.1,
                "physics_loss": 0.123,
                "constraint_loss": 0.045,
            },
        )
        out_phys = tr_common.evaluate_rollout_run(
            phys_trainer, roll_ds, ctx, roll_norm, tmp_path, n_radial=16, cases=1
        )
        assert out_phys.metrics["physics_loss"] == pytest.approx(0.123)
        assert out_phys.metrics["teacher_forced_physics_loss"] == pytest.approx(0.123)
        assert out_phys.metrics["teacher_forced_constraint_loss"] == pytest.approx(0.045)
        assert out_phys.metrics["recursive_shared_pde_residual_mse"] > 0.0


def test_pfr_heat_reference_residuals_in_fno_and_deeponet_fno(tmp_path: Path) -> None:
    """PFR-heat FNO and DeepONet-FNO evaluators log shared model and reference BVP residuals."""
    sim = PFRHeatSim()
    records = [
        sim.run_case(
            sim.make_case(
                {
                    "inlet_flow_a": fa,
                    "inlet_concentration_a": 0.075,
                    "inlet_temperature": 390.0,
                    "outer_temperature": 320.0,
                    "volumetric_heat_transfer": 4000.0,
                    "wall_aspect_ratio_sq": 0.2,
                    "interface_biot": 1.5,
                    "inner_radius": 1.0,
                    "outer_radius": 2.0,
                    "n_axial_points": 11,
                    "n_radial_points": 7,
                    "tolerance": 1.0e-4,
                    "max_nodes": 5000,
                }
            )
        )
        for fa in (75.0, 85.0)
    ]
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split("train", records, overwrite=True)
    gen.save_split("test", records, overwrite=True)

    pfr_norm, wall_norm, shape = fit_training_normalizers(tmp_path)
    raw = pfr_raw_dataset(tmp_path, "test")
    try:
        ds = CoupledPFRHeatDataset(raw, pfr_norm, wall_norm, shape)
        ref_res = pfr_fno.evaluate_pfr_heat_reference_residuals(
            ds, pfr_norm, wall_norm, torch.device("cpu"), batch_size=2
        )
        assert ref_res["reference_shared_pde_residual_mse"] >= 0.0
        assert ref_res["reference_shared_bc_residual_mse"] >= 0.0
        assert ref_res["reference_shared_pde_residual_mse"] == pytest.approx(
            (
                ref_res["reference_species_loss"]
                + ref_res["reference_gas_loss"]
                + ref_res["reference_solid_loss"]
            )
            / 3.0
        )

        ctx = RunContext(
            paths=RunPaths(tmp_path / "pfr_eval"),
            seed=0,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )

        class _StubCoupledFNO(nn.Module):
            def forward(self, pfr_x: torch.Tensor, wall_c: torch.Tensor) -> dict[str, torch.Tensor]:
                return {
                    "pfr": torch.zeros(pfr_x.shape[0], 4, pfr_x.shape[-1]),
                    "wall": torch.zeros(wall_c.shape[0], 1, wall_c.shape[-2], wall_c.shape[-1]),
                }

        fno_trainer = SimpleNamespace(
            model=_StubCoupledFNO(),
            config={"batch_size": 2},
            evaluate_losses=lambda *_a: {
                "species_loss": 0.3,
                "gas_loss": 0.6,
                "solid_loss": 0.9,
                "bc_loss": 0.2,
            },
        )
        fno_out = pfr_fno.evaluate_run(fno_trainer, ds, ctx, pfr_norm, wall_norm, cases=1)
        assert fno_out.metrics["shared_pde_residual_mse"] == pytest.approx(0.6)
        assert fno_out.metrics["shared_bc_residual_mse"] == pytest.approx(0.2)
        assert fno_out.metrics["reference_shared_pde_residual_mse"] == pytest.approx(
            ref_res["reference_shared_pde_residual_mse"]
        )

        class _StubHybrid(nn.Module):
            def forward(self, pfr_branch: torch.Tensor, z: torch.Tensor, wall_c: torch.Tensor) -> dict[str, torch.Tensor]:
                del pfr_branch
                return {
                    "pfr": torch.zeros(z.shape[0], 4, z.shape[-1]),
                    "wall": torch.zeros(wall_c.shape[0], 1, wall_c.shape[-2], wall_c.shape[-1]),
                }

        don_trainer = SimpleNamespace(
            model=_StubHybrid(),
            config={"batch_size": 2},
            evaluate_losses=lambda *_a: {
                "species_loss": 0.15,
                "gas_loss": 0.3,
                "solid_loss": 0.45,
                "bc_loss": 0.1,
            },
        )
        don_out = pfr_don_fno.evaluate_run(don_trainer, ds, ctx, pfr_norm, wall_norm, cases=1)
        assert don_out.metrics["shared_pde_residual_mse"] == pytest.approx(0.3)
        assert don_out.metrics["reference_shared_pde_residual_mse"] == pytest.approx(
            ref_res["reference_shared_pde_residual_mse"]
        )
    finally:
        raw.close()


def _write_canonical_physics_run(
    runs_root: Path,
    *,
    problem_id: str,
    model_id: str,
    run_id: str,
    protocol: str,
    seeds: tuple[int, ...],
    git_commit: str,
    metrics: dict[str, float],
    t_prep: float | None = 0.5,
    t_tune: float | None = 10.0,
    t_train: float | None = 20.0,
    t_inf: float | None = 0.05,
    best_config: dict[str, Any] | None = None,
    trials: tuple[dict[str, Any], ...] = (),
    extra_provenance: dict[str, Any] | None = None,
) -> Path:
    cfg = best_config or {"epochs": 20, "batch_size": 8}

    def _populate(ctx: RunContext, seed_val: int) -> None:
        store = ArtifactStore(ctx)
        manifest = build_manifest(
            ctx,
            problem_id=problem_id,
            model_id=model_id,
            benchmark_protocol_id=protocol,
            dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
            fields=("u",),
            channels=("u",),
            units={"u": "-"},
            coordinates=("x",),
            selected_test_case_ids=(0,),
            parameter_count=100,
            tuning_budget={"samples": 2, "epochs": 10},
            project_root=runs_root,
            timings={
                "data_generation_seconds": 1.0,
                "tuning_seconds": t_tune,
                "final_training_seconds": t_train,
                "inference_seconds": t_inf,
            },
            status="completed",
        )
        manifest["git_commit"] = git_commit
        manifest["completed_at"] = "2026-06-01T00:00:00+00:00"
        if t_prep is not None:
            manifest["timings"]["preprocessing_seconds"] = t_prep
        store.write_manifest(manifest)
        store.write_best_config({**cfg, "seed": seed_val})
        store.write_history((MetricEvent(1, "val", "relative_l2", 0.05),))
        store.write_metrics(metrics)
        store.write_tuning_trials(trials)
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
        _populate(parent_ctx, seeds[0])
        return parent_ctx.paths.run_dir

    parent_store = ArtifactStore(parent_ctx)
    parent_manifest = build_manifest(
        parent_ctx,
        problem_id=problem_id,
        model_id=model_id,
        benchmark_protocol_id=protocol,
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
        fields=("u",),
        channels=("u",),
        units={"u": "-"},
        coordinates=("x",),
        selected_test_case_ids=(0,),
        parameter_count=100,
        tuning_budget={"samples": 2, "epochs": 10},
        project_root=runs_root,
        timings={
            "data_generation_seconds": 1.0,
            "tuning_seconds": t_tune,
            "final_training_seconds": t_train,
            "inference_seconds": t_inf,
        },
        status="completed",
    )
    parent_manifest["git_commit"] = git_commit
    parent_manifest["completed_at"] = "2026-06-01T00:00:00+00:00"
    parent_manifest["seeds"] = list(seeds)
    if t_prep is not None:
        parent_manifest["timings"]["preprocessing_seconds"] = t_prep
    parent_store.write_manifest(parent_manifest)
    parent_store.write_best_config(cfg)
    parent_store.write_tuning_trials(trials)
    for seed_val in seeds:
        _populate(parent_ctx.seed_child(seed_val), seed_val)
    return parent_ctx.paths.run_dir


def test_physics_comparison_export_coverage_and_matched_tuning_progress(
    tmp_path: Path,
) -> None:
    """Unified comparison table separates TF vs recursive residuals and enforces matched frozen runs."""
    runs_root = tmp_path / "runs"
    trials_data = (
        {"trial_id": "t0", "status": "TERMINATED", "metric": "best_valid_relative_l2", "value": 0.08},
        {"trial_id": "t1", "status": "TERMINATED", "metric": "best_valid_relative_l2", "value": 0.03},
    )
    trials_phys = (
        {"trial_id": "t0", "status": "TERMINATED", "metric": "best_valid_relative_l2", "value": 0.06},
        {"trial_id": "t1", "status": "TERMINATED", "metric": "best_valid_relative_l2", "value": 0.02},
    )
    r_pfr_data = _write_canonical_physics_run(
        runs_root,
        problem_id="pfr_heat",
        model_id="fno_data",
        run_id="frozen_01",
        protocol="operator-cartesian-v1",
        seeds=(1, 2, 3, 4, 5),
        git_commit="abc1234",
        metrics={
            "relative_l2": 0.0021,
            "shared_pde_residual_mse": 1.2e-2,
            "shared_bc_residual_mse": 4.5e-3,
            "reference_shared_pde_residual_mse": 3.1e-4,
            "reference_shared_bc_residual_mse": 1.0e-5,
        },
        trials=trials_data,
    )
    r_pfr_phys = _write_canonical_physics_run(
        runs_root,
        problem_id="pfr_heat",
        model_id="fno_physics",
        run_id="frozen_01",
        protocol="operator-cartesian-v1",
        seeds=(1, 2, 3, 4, 5),
        git_commit="abc1234",
        metrics={
            "relative_l2": 0.0019,
            "shared_pde_residual_mse": 8.0e-4,
            "shared_bc_residual_mse": 2.0e-4,
            "reference_shared_pde_residual_mse": 3.1e-4,
            "reference_shared_bc_residual_mse": 1.0e-5,
        },
        trials=trials_phys,
    )
    # Rollout run with distinct recursive shared-stencil vs teacher-forced residuals (under-seeded: 1 seed)
    _write_canonical_physics_run(
        runs_root,
        problem_id="pipe_flow_transient",
        model_id="rollout_physics_deeponet_data",
        run_id="single_seed_01",
        protocol="rollout-one-step-v1",
        seeds=(1,),
        git_commit="abc1234",
        metrics={
            "relative_l2": 0.015,
            "recursive_shared_pde_residual_mse": 9.5e-3,
            "recursive_shared_bc_residual_mse": 1.1e-3,
            "teacher_forced_physics_loss": 2.8e-3,
            "teacher_forced_constraint_loss": 4.0e-4,
            "reference_shared_pde_residual_mse": 1.95e-4,
            "reference_shared_bc_residual_mse": 2.0e-6,
        },
        t_train=None,  # Missing training time must render "--" for T_tune + T_train
    )
    # Smoke run with max_cases must be excluded!
    _write_canonical_physics_run(
        runs_root,
        problem_id="pfr_heat",
        model_id="fno_data",
        run_id="smoke_99",
        protocol="operator-cartesian-v1",
        seeds=(1, 2, 3, 4, 5),
        git_commit="abc1234",
        metrics={"relative_l2": 0.99},
        extra_provenance={"max_cases": 2},
    )

    out_dir = tmp_path / "tables"
    written = export_physics_comparison(runs_root, out_dir, min_seeds=1, target_seeds=5)
    tex = written["tex"].read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"\bottomrule" in tex
    assert "|c|" not in tex and "|l|" not in tex
    assert "smoke\\_99" not in tex
    assert r"9.50 \times 10^{-3}" in tex  # recursive shared PDE MSE
    assert r"2.80 \times 10^{-3}" in tex  # teacher-forced PDE MSE kept distinct
    assert r"1.95 \times 10^{-4}" in tex  # analytical reference baseline
    assert "e-03" not in tex

    payload = json.loads(written["json"].read_text(encoding="utf-8"))
    audit = payload["coverage_audit"]
    assert audit["complete_count"] == 2
    assert audit["single_frozen_commit"] is True
    assert any(u["base_architecture"] == "rollout_physics_deeponet" for u in audit["under_seeded"])
    assert len(audit["missing"]) > 0

    # Matched tuning-progress plotting succeeds for frozen runs and writes provenance sidecar
    fig_path, sidecar_path = pfr_plot.plot_matched_tuning_progress(
        [r_pfr_data, r_pfr_phys],
        tmp_path / "plots" / "tuning_progress.png",
        expected_table_runs=[r_pfr_data, r_pfr_phys],
    )
    assert fig_path.is_file()
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["verified_against_table_runs"] is True
    assert [r["model_id"] for r in sidecar["runs"]] == ["fno_data", "fno_physics"]

    # Drifted run (different commit / run_id / config) MUST be rejected loudly by verify_matched_runs!
    drifted = _write_canonical_physics_run(
        runs_root,
        problem_id="pfr_heat",
        model_id="fno_physics",
        run_id="unmatched_02",
        protocol="operator-cartesian-v1",
        seeds=(1, 2, 3, 4, 5),
        git_commit="def5678",
        metrics={"relative_l2": 0.005},
        best_config={"epochs": 40, "batch_size": 16},
        trials=trials_phys,
    )
    with pytest.raises(ValueError, match="Frozen table/plot run mismatch"):
        verify_matched_runs([r_pfr_data, r_pfr_phys], [r_pfr_data, drifted])
    with pytest.raises(ValueError, match="Frozen table/plot run mismatch"):
        pfr_plot.plot_matched_tuning_progress(
            [r_pfr_data, drifted],
            tmp_path / "plots" / "bad.png",
            expected_table_runs=[r_pfr_data, r_pfr_phys],
        )
