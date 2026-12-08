"""End-to-end producer-to-plotter integration test for transient pipe flow (#53)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.figure
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.experiments import (
    ArtifactStore,
    MetricEvent,
    RunContext,
    build_manifest,
    load_run,
)
from chem_operator.normalization import ZScoreNormalizer
from chem_operator.plotting import plot_selected_runs
from chem_operator.sampling import Constant
from experiments.pipe_flow_transient.common import evaluate_rollout_run
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)


def test_transient_pipe_rollout_producer_persists_params_into_case_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real TransientHagenPoiseuillePipeFlowSim -> evaluate_rollout_run -> ArtifactStore -> plot_selected_runs."""
    sim = TransientHagenPoiseuillePipeFlowSim(
        parameter_space={
            "radius": Constant(1.25e-3),
            "length": Constant(0.35),
            "pressure_drop": Constant(65.0),
            "dynamic_viscosity": Constant(1.2e-3),
            "density": Constant(990.0),
            "n_time_points": Constant(5),
            "n_radial_points": Constant(6),
            "max_fourier_number": Constant(0.5),
        },
        series_terms=15,
    )
    data_dir = tmp_path / "data"
    gen = SimulationDatasetGenerator(sim, data_dir, seed=0)
    gen.save_split("test", gen.generate_split("test", n_cases=2, seed=0), overwrite=True)

    normalizer = ZScoreNormalizer(
        stats={
            "mean": {
                "velocity": 0.0,
                "radius": 0.0,
                "length": 0.0,
                "dynamic_viscosity": 0.0,
                "pressure_drop": 0.0,
                "density": 0.0,
            },
            "std": {
                "velocity": 1.0,
                "radius": 1.0,
                "length": 1.0,
                "dynamic_viscosity": 1.0,
                "pressure_drop": 1.0,
                "density": 1.0,
            },
            "mean_delta": {"velocity": 0.0},
            "std_delta": {"velocity": 1.0},
        },
        variable_field_order=("velocity",),
        constant_field_order=("radius", "length", "dynamic_viscosity", "pressure_drop", "density"),
    )

    class _StubModel(nn.Module):
        def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return branch[:, : x.shape[-1]]

    class _StubOneStep(Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            del idx
            return {
                "branch": torch.ones(6 + 5 + 2, dtype=torch.float32),
                "x": torch.linspace(0.0, 1.0, 6, dtype=torch.float32),
                "y": torch.ones(6, dtype=torch.float32),
            }

    ctx = RunContext.create(
        tmp_path / "runs",
        problem="pipe_flow_transient",
        model="rollout_deeponet",
        run_id="e2e",
        seed=1,
        device="cpu",
    )
    trainer = SimpleNamespace(
        model=_StubModel(),
        config={"batch_size": 2},
        evaluate_losses=lambda *_a: {"data_loss": 0.0},
    )
    outcome = evaluate_rollout_run(
        trainer, _StubOneStep(), ctx, normalizer, data_dir, n_radial=6, cases=1
    )
    assert "selected_test_case_parameters" in outcome.metadata

    store = ArtifactStore(ctx)
    manifest = build_manifest(
        ctx,
        problem_id="pipe_flow_transient",
        model_id="rollout_deeponet",
        benchmark_protocol_id="rollout-v1",
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
        fields=("velocity",),
        channels=("velocity",),
        units={"velocity": "m/s"},
        coordinates=("t", "r"),
        selected_test_case_ids=(0,),
        parameter_count=16,
        tuning_budget={},
        project_root=tmp_path,
        status="completed",
    )
    manifest["completed_at"] = "2026-01-01T00:00:00+00:00"
    manifest["evaluation_metadata"] = dict(outcome.metadata)
    store.write_manifest(manifest)
    store.write_best_config({"batch_size": 2})
    store.write_history((MetricEvent(1, "val", "relative_l2", 0.1),))
    store.write_metrics(outcome.metrics)
    store.write_tuning_trials(())
    store.write_reconstructions(**outcome.reconstructions)
    store.write_torch_checkpoint({"state_dict": {}})

    cbar_labels: list[str] = []
    orig_savefig = matplotlib.figure.Figure.savefig

    def _capture(self, path, *args, **kwargs):
        if Path(path).name == "case_00.png":
            cbar_labels.extend(ax.get_ylabel() for ax in self.axes[3:])
        return orig_savefig(self, path, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", _capture)

    plots_dir = tmp_path / "plots"
    plot_selected_runs((load_run(ctx.paths.run_dir),), plots_dir, cases=1)

    assert cbar_labels == ["velocity [m/s]", "velocity [m/s]", "|Error| [m/s]"]
    meta_path = plots_dir / "rollout_deeponet" / "e2e" / "case_metadata.json"
    sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
    params = sidecar["cases"][0]["parameters"]
    # Exact float64 sampled precision preserved from metadata["params"] (no float32 truncation!)
    assert params["radius"] == 1.25e-3
    assert params["length"] == 0.35
    assert params["pressure_drop"] == 65.0
    assert params["dynamic_viscosity"] == 1.2e-3
    assert params["density"] == 990.0
    assert params["n_time_points"] == 5
    assert params["n_radial_points"] == 6
