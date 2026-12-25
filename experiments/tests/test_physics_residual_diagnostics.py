"""Numerical and evaluator checks for shared physics residual diagnostics (#49)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from experiments.pfr_heat import deeponet_fno as pfr_don_fno
from experiments.pfr_heat import fno as pfr_fno
from experiments.pfr_heat.common import (
    CoupledPFRHeatDataset,
    fit_training_normalizers,
)
from experiments.pfr_heat.common import raw_dataset as pfr_raw_dataset
from experiments.pfr_heat.dataset_generator import PFRHeatSim
from experiments.pipe_flow.dataset_generator import HagenPoiseuillePipeFlowSim
from experiments.pipe_flow.physics_data import (
    PipeCases,
    PipeProfileDataset,
    fit_physics_normalization,
    load_physics_split,
    raw_split,
    steady_pipe_physics_metrics,
    steady_pipe_shared_residuals,
)
from experiments.pipe_flow_transient import common as tr_common
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)
from test_pfr_heat import _small_case
from torch import nn

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import (
    RunContext,
    RunPaths,
)


@pytest.mark.parametrize("records", ["legacy", "current", "mixed_seeds"])
def test_steady_table_requires_current_residual_scale(tmp_path: Path, records) -> None:
    """Old steady diagnostics must not be compared with the rescaled momentum loss."""
    import csv
    import math
    import runpy

    exporter = runpy.run_path(str(Path(__file__).resolve().parents[2] / "paper/export_model_tables.py"))
    members = [(tmp_path, records == "current")]
    if records == "mixed_seeds":
        members.append((tmp_path / "seeds" / "1", True))
    for directory, current in members:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "manifest.json").write_text('{"status": "completed"}', encoding="utf-8")
        with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("split", "metric", "value"))
            writer.writerow(("test", "shared_pde_residual_mse_v2" if current else "shared_pde_residual_mse",
                             5.25 if current else 0.328125))
            writer.writerow(("test", "shared_bc_residual_mse", 0.25))
    for model in ("physics_deeponet", "physics_pod_deeponet", "physics_fno"):
        for variant in ("data", "physics"):
            metrics = exporter["RESIDUAL_METRICS"][("pipe_flow", f"{model}_{variant}")]
            value = exporter["run_residual"](tmp_path / "manifest.json", metrics)
            if records == "current":
                assert value == pytest.approx(5.5)
            else:
                assert math.isnan(value)
    if records == "legacy":
        # Transient diagnostics have not changed scale and still use the original key.
        metrics = exporter["RESIDUAL_METRICS"][("pipe_flow_transient", "field_physics_fno_data")]
        assert exporter["run_residual"](tmp_path / "manifest.json", metrics) == pytest.approx(0.578125)


def test_reference_residual_table_has_one_row_per_group() -> None:
    """Each problem and residual group gets one reference residual, which its runs must agree on."""
    import runpy

    import pandas as pd

    exporter = runpy.run_path(str(Path(__file__).resolve().parents[2] / "paper/export_model_tables.py"))
    reference_metric = exporter["reference_metric"]
    assert reference_metric("recursive_shared_pde_residual_mse") == "reference_shared_pde_residual_mse"
    assert reference_metric("shared_pde_residual_mse_v2") == "reference_shared_pde_residual_mse_v2"
    assert reference_metric("species_pde_loss") == "reference_species_pde_loss"
    residual, reference = exporter["RESIDUAL"], exporter["REFERENCE_RESIDUAL"]
    frame = pd.DataFrame.from_records([
        ("pipe_flow_transient", "field_physics_fno_data", 0.5, 2e-4),
        ("pipe_flow_transient", "field_physics_deeponet_physics", 0.03, 2e-4),
        ("pipe_flow_transient", "rollout_physics_fno_data", 40.0, 1.9e-4),
        ("pfr_heat", "fno_physics", 0.025, 0.0375),
    ], columns=["problem_id", "model_id", residual, reference])
    table = exporter["render_physics_reference_table"](frame)
    assert r"Steady pipe & All & - & - \\" in table
    assert r"Field models & $2.00\times10^{-4}$ & $3.00\times10^{-2}$ -- $5.00\times10^{-1}$ \\" in table
    assert r"Rollouts & $1.90\times10^{-4}$ & $4.00\times10^{1}$ \\" in table
    assert r"PFR with wall & All & $3.75\times10^{-2}$ & $2.50\times10^{-2}$ \\" in table

    frame.loc[1, reference] = 3e-4
    with pytest.raises(ValueError, match="differ between runs"):
        exporter["render_physics_reference_table"](frame)


def test_steady_pipe_shared_residuals_and_evaluators(tmp_path: Path) -> None:
    """The steady pipe stencil scores the dimensionless equation and reports reference baselines."""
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
    assert float(exact["shared_pde_residual_mse_v2"]) < 1.0e-9
    assert float(exact["shared_bc_residual_mse"]) < 1.0e-9

    perturbed = steady_pipe_shared_residuals(
        train_data.target * 1.15 + 0.01,
        train_data.coordinates,
        train_data.radius,
        train_data.viscosity,
        train_data.pressure_gradient,
    )
    assert float(perturbed["shared_pde_residual_mse_v2"]) > 1.0e-3
    assert float(perturbed["shared_bc_residual_mse"]) > 1.0e-3

    # Every steady model is scored by steady_pipe_physics_metrics. A zero normalized
    # output is a constant profile, which leaves -x u'' - u' - 4x = -4x at the
    # interior nodes and zero slope at the centerline.
    ctx = RunContext(
        paths=RunPaths(tmp_path / "steady_eval"),
        seed=0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    class _ZeroProfile(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)

    reader = raw_split(tmp_path, "test")
    try:
        cases = PipeCases(reader)
        dataset = PipeProfileDataset(cases, stats)
        trainer = SimpleNamespace(
            model=_ZeroProfile(),
            config={"batch_size": 2},
            evaluate_losses=lambda *_a: {"pde_loss": 0.25, "boundary_loss": 0.1},
        )
        metrics = steady_pipe_physics_metrics(trainer, dataset, ctx, stats)
        nonuniform = cases[0]
        nonuniform["coordinates"][4, 0] += nonuniform["radius"].item() / 100
        with pytest.raises(ValueError, match="uniform centerline-to-wall grid"):
            PipeProfileDataset([nonuniform], stats)[0]
    finally:
        reader.close()

    assert metrics["pde_loss"] == 0.25
    assert metrics["boundary_loss"] == 0.1
    interior = torch.linspace(0.0, 1.0, 16, dtype=torch.float64)[1:-1]
    assert metrics["shared_pde_residual_mse_v2"] == pytest.approx(float((4.0 * interior).square().mean()), rel=1.0e-5)
    assert metrics["shared_centerline_residual_mse"] == pytest.approx(0.0, abs=1.0e-9)
    assert metrics["reference_shared_pde_residual_mse_v2"] < 1.0e-9
    assert metrics["reference_shared_bc_residual_mse"] < 1.0e-9


@pytest.mark.parametrize("include_initial, expected_bc", [(True, 4 / 9), (False, 2 / 3)])
def test_transient_boundary_average_excludes_supplied_initial_state(include_initial, expected_bc):
    # Unit velocity scale, zero initial state, then u=x. Wall and centerline
    # squared residuals each average to 2/3 over the three time points.
    velocity = torch.tensor([[[0., 0., 0.], [0., 0.5, 1.], [0., 0.5, 1.]]])
    residuals = tr_common.transient_pipe_shared_residuals(
        velocity,
        torch.tensor([[0., 1., 2.]]),
        torch.tensor([[0., 0.5, 1.]]),
        torch.tensor([[1., 1., 1., 4., 1.]]),
        tr_common.make_physics_informer("TransientHagenPoiseuille", 0.5, torch.device("cpu")),
        radial_spacing=0.5,
        include_initial=include_initial,
    )
    assert float(residuals["shared_bc_residual_mse"]) == pytest.approx(expected_bc)


def test_transient_pipe_shared_residuals_field_and_rollout_separation(tmp_path: Path) -> None:
    """Transient pipe field and rollout evaluators share one stencil and separate TF vs recursive residuals."""
    sim = TransientHagenPoiseuillePipeFlowSim()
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
            "series_terms": 25,
        }
        rec = sim.run_case(sim.make_case(case_params))
        rec.metadata["params"] = dict(case_params)
        records.append(rec)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split("train", records, overwrite=True)
    gen.save_split("test", records, overwrite=True)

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
        field_trainer = SimpleNamespace(
            model=_ZeroFieldModel(),
            config={"batch_size": 2},
            checkpoint_metadata={"normalizer": field_norm.state_dict()},
            evaluate_losses=lambda *_a: {"pde_loss": 0.4, "boundary_loss": 0.2},
        )
        f_metrics = tr_common.physics_metrics(field_trainer, field_ds, ctx)
        assert f_metrics["pde_loss"] == 0.4
        assert f_metrics["shared_pde_residual_mse"] > 0.0
        assert 0.0 <= f_metrics["reference_shared_pde_residual_mse"] < 5.0e-2
        assert f_metrics["reference_shared_bc_residual_mse"] < 1.0e-4

    # Rollout evaluation separates teacher-forced and recursive residuals.
    roll_norm = tr_common.fit_rollout_normalizer(tmp_path)

    class _RolloutStub(nn.Module):
        def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            nr = x.shape[-1]
            return 0.9 * branch[:, :nr] + 0.05 * (1.0 - x * x)

    with tr_common.open_rollout_split(tmp_path, "test", roll_norm, n_radial=16, cache=True) as roll_ds:
        # Case A: data-only rollout trainer without pde_loss in diagnostics still logs TF + recursive + ref!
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
        assert out_data.metrics["recursive_shared_bc_residual_mse"] == pytest.approx(
            (out_data.metrics["recursive_shared_wall_residual_mse"]
             + out_data.metrics["recursive_shared_centerline_residual_mse"]) / 2.0
        )
        assert "recursive_shared_ic_residual_mse" not in out_data.metrics
        assert out_data.metrics["reference_shared_bc_residual_mse"] == pytest.approx(
            1.5 * f_metrics["reference_shared_bc_residual_mse"], abs=1.0e-10
        )
        assert out_data.metrics["reference_shared_pde_residual_mse"] == pytest.approx(
            f_metrics["reference_shared_pde_residual_mse"], rel=1.0e-5
        )
        # Teacher-forced backward-stencil residual and recursive centered-stencil residual are distinct!
        assert out_data.metrics["teacher_forced_physics_loss"] != pytest.approx(
            out_data.metrics["recursive_shared_pde_residual_mse"], rel=1.0e-3
        )

        # Case B: physics rollout trainer preserves pde_loss AND mirrors teacher_forced_physics_loss
        phys_trainer = SimpleNamespace(
            model=_RolloutStub(),
            config={"batch_size": 4, "target": "state"},
            evaluate_losses=lambda *_a: {
                "data_loss": 0.1,
                "pde_loss": 0.123,
                "boundary_loss": 0.045,
            },
        )
        out_phys = tr_common.evaluate_rollout_run(
            phys_trainer, roll_ds, ctx, roll_norm, tmp_path, n_radial=16, cases=1
        )
        assert out_phys.metrics["pde_loss"] == pytest.approx(0.123)
        assert out_phys.metrics["teacher_forced_physics_loss"] == pytest.approx(0.123)
        assert out_phys.metrics["teacher_forced_constraint_loss"] == pytest.approx(0.045)
        assert out_phys.metrics["recursive_shared_pde_residual_mse"] > 0.0


def test_pfr_heat_reference_residuals_in_fno_and_deeponet_fno(tmp_path: Path) -> None:
    """PFR-heat FNO and DeepONet-FNO evaluators log shared model and reference BVP residuals."""
    sim = PFRHeatSim()
    records = [_small_case(sim, inlet_flow_a=flow, n_axial_points=11) for flow in (75.0, 85.0)]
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
                ref_res["reference_species_pde_loss"]
                + ref_res["reference_gas_energy_pde_loss"]
                + ref_res["reference_wall_energy_pde_loss"]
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
                "species_pde_loss": 0.3,
                "gas_energy_pde_loss": 0.6,
                "wall_energy_pde_loss": 0.9,
                "boundary_loss": 0.2,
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
                "species_pde_loss": 0.15,
                "gas_energy_pde_loss": 0.3,
                "wall_energy_pde_loss": 0.45,
                "boundary_loss": 0.1,
            },
        )
        don_out = pfr_don_fno.evaluate_run(don_trainer, ds, ctx, pfr_norm, wall_norm, cases=1)
        assert don_out.metrics["shared_pde_residual_mse"] == pytest.approx(0.3)
        assert don_out.metrics["reference_shared_pde_residual_mse"] == pytest.approx(
            ref_res["reference_shared_pde_residual_mse"]
        )
    finally:
        raw.close()


def test_real_data_variant_trainers_log_nonzero_heldout_residuals(tmp_path: Path) -> None:
    """Data-only trainer configuration still computes held-out physics diagnostics."""
    from experiments.pipe_flow_transient import field_physics_deeponet as field_don

    # 1) Real transient-pipe field_physics_deeponet variant="data" + physics_metrics
    sim_tr = TransientHagenPoiseuillePipeFlowSim()
    tr_params = {
        "radius": 1.0e-3,
        "length": 0.2,
        "pressure_drop": 50.0,
        "dynamic_viscosity": 1.0e-3,
        "density": 1000.0,
        "n_time_points": 5,
        "n_radial_points": 7,
        "max_fourier_number": 0.4,
        "series_terms": 15,
    }
    tr_rec = sim_tr.run_case(sim_tr.make_case(tr_params))
    tr_rec.metadata["params"] = dict(tr_params)
    tr_dir = tmp_path / "real_tr"
    tr_dir.mkdir()
    gen_real_tr = SimulationDatasetGenerator(sim_tr, tr_dir, seed=0)
    for split in ("train", "valid", "test"):
        gen_real_tr.save_split(split, [tr_rec], overwrite=True)
    norm = tr_common.fit_normalizer(tr_dir)
    with tr_common.open_field_split(tr_dir, "test", norm) as f_ds:
        pde_name = tr_common.dataset_pde_name(f_ds.dataset)
        spacing = tr_common.adapter_radial_spacing(f_ds)
        shape = tuple(int(s) for s in f_ds[0]["y"].shape[-2:])
        ctx = RunContext(
            paths=RunPaths(tmp_path / "real_field_don"),
            seed=0,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        cfg = {
            "branch_width": 8,
            "trunk_width": 8,
            "latent_width": 4,
            "depth": 2,
            "activation": "tanh",
            "learning_rate": 1.0e-3,
            "weight_decay": 0.0,
            "batch_size": 2,
            "epochs": 1,
        }
        trainer = field_don.make_trainer(
            cfg, ctx, norm, shape, pde_name=pde_name, radial_spacing=spacing, variant="data"
        )
        trainer.model = field_don.model_from_config(cfg, shape, ctx.device)
        m = tr_common.physics_metrics(trainer, f_ds, ctx)
        assert m["pde_loss"] > 0.0
        assert m["shared_pde_residual_mse"] > 0.0
        assert m["shared_pde_residual_mse"] == pytest.approx(m["pde_loss"], rel=1.0e-5)
        assert m["reference_shared_pde_residual_mse"] >= 0.0

    # 2) Real transient-pipe rollout_physics_trainer variant="data"
    rollout_norm = tr_common.fit_rollout_normalizer(tr_dir)
    with tr_common.open_rollout_split(tr_dir, "test", rollout_norm, n_radial=7) as r_ds:
        r_ctx = RunContext(
            paths=RunPaths(tmp_path / "real_rollout_don"),
            seed=0,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        r_cfg = {
            "branch_width": 8,
            "trunk_width": 8,
            "latent_width": 4,
            "depth": 2,
            "activation": "tanh",
            "learning_rate": 1.0e-3,
            "weight_decay": 0.0,
            "batch_size": 4,
            "epochs": 1,
            "target": "state",
        }
        r_trainer = tr_common.rollout_physics_trainer(
            lambda c: tr_common.RolloutDeepONet(c, 7).to(r_ctx.device),
            r_cfg,
            rollout_norm,
            informer=tr_common.make_physics_informer(pde_name, spacing, r_ctx.device),
            pde_name=pde_name,
            radial_spacing=spacing,
            variant="data",
            checkpoint_metadata={"variant": "data"},
        )
        r_trainer.model = tr_common.RolloutDeepONet(r_cfg, 7).to(r_ctx.device)
        r_out = tr_common.evaluate_rollout_run(
            r_trainer, r_ds, r_ctx, rollout_norm, tr_dir, n_radial=7, cases=1
        )
        assert r_out.metrics["teacher_forced_physics_loss"] > 0.0
        assert r_out.metrics["recursive_shared_pde_residual_mse"] > 0.0
        assert r_out.metrics["reference_shared_pde_residual_mse"] >= 0.0

    # 3) Real pfr_heat/fno.make_trainer variant="data"
    pfr_sim = PFRHeatSim()
    pfr_rec = _small_case(pfr_sim)
    pfr_dir = tmp_path / "real_pfr"
    pfr_dir.mkdir()
    gen_real_pfr = SimulationDatasetGenerator(pfr_sim, pfr_dir, seed=0)
    for split in ("train", "valid", "test"):
        gen_real_pfr.save_split(split, [pfr_rec], overwrite=True)
    pfr_norm, wall_norm, pfr_shape = fit_training_normalizers(pfr_dir)
    raw_pfr = pfr_raw_dataset(pfr_dir, "test")
    try:
        pfr_ds = CoupledPFRHeatDataset(raw_pfr, pfr_norm, wall_norm, pfr_shape)
        pfr_ctx = RunContext(
            paths=RunPaths(tmp_path / "real_pfr_fno"),
            seed=0,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        pfr_cfg = {
            "pfr_modes": 4,
            "wall_modes_z": 4,
            "wall_modes_r": 3,
            "latent_channels": 4,
            "n_layers": 2,
            "padding": 2,
            "decoder_layers": 1,
            "decoder_layer_size": 8,
            "learning_rate": 1.0e-3,
            "weight_decay": 0.0,
            "batch_size": 2,
            "epochs": 1,
        }
        pfr_trainer = pfr_fno.make_trainer(
            pfr_cfg, pfr_ctx, pfr_norm, wall_norm, pfr_shape, variant="data"
        )
        pfr_trainer.model = pfr_fno.model_from_config(pfr_cfg, pfr_norm, wall_norm, pfr_ctx.device)
        pfr_out = pfr_fno.evaluate_run(pfr_trainer, pfr_ds, pfr_ctx, pfr_norm, wall_norm, cases=1)
        assert pfr_out.metrics["shared_pde_residual_mse"] > 0.0
        assert pfr_out.metrics["shared_bc_residual_mse"] > 0.0
        assert pfr_out.metrics["reference_shared_pde_residual_mse"] >= 0.0
    finally:
        raw_pfr.close()
