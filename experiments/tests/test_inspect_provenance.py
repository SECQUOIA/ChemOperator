"""Tests for HDF5 dataset provenance inspection and species-activity extraction (#52)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chem_operator.datasets import (
    CaseParameters,
    CaseSimulator,
    SimulationDatasetGenerator,
    SimulationRecord,
)
from chem_operator.experiments import (
    ArtifactStore,
    RunContext,
    build_manifest,
)
from chem_operator.sampling import Constant, Uniform
from experiments.inspect_provenance import (
    extract_case_parameters,
    main as inspect_main,
    summarize_hdf5_split,
    summarize_run_provenance,
)


class _ToySpeciesSimulator(CaseSimulator):
    name = "toy_cstr"

    def __init__(self) -> None:
        self._parameter_space = {
            "T0": Uniform(800.0, 900.0),
            "tau": Constant(0.25),
        }

    @property
    def parameter_space(self):
        return self._parameter_space

    def make_case(self, params: dict[str, Any]) -> CaseParameters:
        return CaseParameters(
            initial_conditions={"gas/T": float(params["T0"])},
            controls={"residence_time": float(params["tau"])},
            geometry={"reactor_volume": 1.0e-3},
        )

    def run_case(self, case: CaseParameters) -> SimulationRecord:
        t = np.linspace(0.0, 1.0, 5)
        t0 = float(case.initial_conditions["gas/T"])
        T = t0 + 100.0 * t
        P = np.full_like(t, 101325.0)
        # 5 species: 2 strongly active, 1 moderately active, 2 essentially zero/inactive
        X = np.column_stack(
            [
                0.5 - 0.3 * t,          # A: range 0.30 (active)
                0.3 * t,                # B: range 0.30 (active)
                0.5 + 1.0e-3 * t,       # N2: range 1e-3 (active above 1e-6)
                np.full_like(t, 1e-9),  # TRACE1: range 0 (inactive)
                np.zeros_like(t),       # TRACE2: range 0 (inactive)
            ]
        )
        return SimulationRecord(
            coordinates={"t": t},
            fields={"T": T, "P": P, "X": X},
            constants=case.geometry | case.controls,
            metadata={
                "mechanism": "toy.yaml",
                "species": ["A", "B", "N2", "TRACE1", "TRACE2"],
                "units": {"t": "s", "T": "K", "P": "Pa", "X": "-"},
                "wall_time": 0.12,
            },
        )


def test_summarize_hdf5_split_and_extract_case_parameters(tmp_path: Path) -> None:
    sim = _ToySpeciesSimulator()
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=123)
    records = gen.generate_split("test", n_cases=4, seed=123)
    gen.save_split("test", records, overwrite=True)
    split_path = tmp_path / "toy_cstr_test.h5"

    summary = summarize_hdf5_split(split_path, activity_threshold=1.0e-6, top_k=3)
    assert summary["simulator"] == "toy_cstr"
    assert summary["split"] == "test"
    assert summary["mechanism"] == "toy.yaml"
    assert summary["total_cases"] == 4
    assert summary["inspected_cases"] == 4
    assert summary["fields"]["T"]["unit"] == "K"
    assert summary["fields"]["T"]["min"] >= 800.0
    assert summary["fields"]["T"]["max"] <= 1000.0

    sp = summary["species_activity"]["X"]
    assert sp["total_species"] == 5
    assert sp["active_by_range_count"] == 3
    assert sp["inactive_by_range_count"] == 2
    assert sp["active_by_range_fraction"] == pytest.approx(0.6)
    top_names = [row["species"] for row in sp["top_active_species"]]
    assert set(top_names[:2]) == {"A", "B"}
    assert top_names[2] == "N2"

    # Extract exact case_00 parameters
    cases = extract_case_parameters(split_path, case_ids=(0, 2))
    assert len(cases) == 2
    assert cases[0]["case_id"] == 0
    assert cases[0]["constants"]["residence_time"] == pytest.approx(0.25)
    assert cases[0]["constants"]["reactor_volume"] == pytest.approx(1.0e-3)
    assert cases[0]["coordinates"]["t"]["min"] == pytest.approx(0.0)
    assert cases[0]["coordinates"]["t"]["max"] == pytest.approx(1.0)
    assert "A" in cases[0]["initial_state"]["X"]
    assert "TRACE2" not in cases[0]["initial_state"]["X"]
    assert cases[0]["metadata"]["mechanism"] == "toy.yaml"
    assert cases[0]["metadata"]["params"]["T0"] == pytest.approx(cases[0]["initial_state"]["T"])

    with pytest.raises(IndexError):
        extract_case_parameters(split_path, case_ids=(10,))


def test_summarize_run_provenance_and_cli(tmp_path: Path) -> None:
    sim = _ToySpeciesSimulator()
    gen = SimulationDatasetGenerator(sim, tmp_path / "data", seed=7)
    gen.save_split("test", gen.generate_split("test", n_cases=2, seed=7), overwrite=True)
    split_path = tmp_path / "data" / "toy_cstr_test.h5"

    ctx = RunContext.create(
        tmp_path / "runs",
        problem="toy_cstr",
        model="pod_deeponet",
        run_id="r0",
        seed=42,
        device="cpu",
        provenance={
            "data_loading": {"data_cache": "auto", "cache_data": False, "num_workers": 0},
            "tuning_resources": {"cpus_per_trial": 1, "gpus_per_trial": 0, "concurrent_trials": 1},
            "requested_seeds": [42],
            "executed_epochs": 15,
        },
    )
    store = ArtifactStore(ctx)
    manifest = build_manifest(
        ctx,
        problem_id="toy_cstr",
        model_id="pod_deeponet",
        benchmark_protocol_id="toy-v1",
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
        fields=("T", "P", "X"),
        channels=("T", "P", "X"),
        units={"T": "K", "P": "Pa", "X": "-"},
        coordinates=("t",),
        selected_test_case_ids=(0,),
        parameter_count=128,
        tuning_budget={"samples": 2, "epochs": 5},
        project_root=tmp_path,
        timings={
            "data_generation_seconds": 1.0,
            "tuning_seconds": 2.0,
            "final_training_seconds": 3.0,
            "inference_seconds": 0.1,
        },
        status="completed",
    )
    manifest["training_metadata"] = {"executed_epochs": 15, "best_epoch": 12, "n_params": 128}
    store.write_manifest(manifest)

    run_summary = summarize_run_provenance(ctx.paths.run_dir, test_split=split_path)
    assert run_summary["hardware"]["total_ram_bytes"] > 0
    assert run_summary["training_metadata"]["executed_epochs"] == 15
    assert len(run_summary["selected_test_cases"]) == 1
    assert run_summary["selected_test_cases"][0]["case_id"] == 0
    assert run_summary["test_split_summary"]["species_activity"]["X"]["active_by_range_count"] == 3

    out_json = tmp_path / "out.json"
    inspect_main(
        [
            "--run-dir",
            str(ctx.paths.run_dir),
            "--split",
            str(split_path),
            "--case-ids",
            "0",
            "--out",
            str(out_json),
        ]
    )
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert "run" in parsed and "cases" in parsed
    assert parsed["cases"][0]["case_id"] == 0
