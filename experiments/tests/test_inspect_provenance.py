"""Tests for HDF5 dataset provenance inspection and species-activity extraction (#52)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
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
    _json_safe,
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
        # 5 species: 2 strongly active, 1 constant high-magnitude bath gas, 2 trace/zero
        X = np.column_stack(
            [
                0.2 - 0.1 * t,           # A: range 0.10 (active by range & magnitude)
                0.1 * t,                 # B: range 0.10 (active by range & magnitude)
                np.full_like(t, 0.78),   # N2: constant bath gas (active by magnitude ONLY!)
                np.full_like(t, 1e-9),   # TRACE1: range 0, mag 1e-9 (inactive)
                np.zeros_like(t),        # TRACE2: range 0, mag 0 (inactive)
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
    # Chan's online variance avoids catastrophic cancellation on constant P = 101325 Pa
    assert summary["fields"]["P"]["mean"] == pytest.approx(101325.0)
    assert summary["fields"]["P"]["std"] == 0.0

    sp = summary["species_activity"]["X"]
    assert sp["total_species"] == 5
    # A and B vary by 0.10; N2 is constant at 0.78 -> active_by_range=2, active_by_magnitude=3
    assert sp["active_by_range_count"] == 2
    assert sp["active_by_magnitude_count"] == 3
    assert sp["inactive_by_range_count"] == 3
    assert sp["active_by_range_fraction"] == pytest.approx(0.4)
    top_names = [row["species"] for row in sp["top_active_species"]]
    assert set(top_names[:2]) == {"A", "B"}

    # Extract exact case_00 parameters via both integer and string HDF5 keys
    cases = extract_case_parameters(split_path, case_ids=(0, "case_0002", "case_01"))
    assert len(cases) == 3
    assert cases[0]["case_id"] == 0
    assert cases[1]["case_id"] == 2
    assert cases[2]["case_id"] == 1
    assert cases[0]["constants"]["residence_time"] == pytest.approx(0.25)
    assert cases[0]["constants"]["reactor_volume"] == pytest.approx(1.0e-3)
    assert cases[0]["coordinates"]["t"]["min"] == pytest.approx(0.0)
    assert cases[0]["coordinates"]["t"]["max"] == pytest.approx(1.0)
    assert "A" in cases[0]["initial_state"]["X"]
    assert "N2" in cases[0]["initial_state"]["X"]
    assert "TRACE2" not in cases[0]["initial_state"]["X"]
    assert cases[0]["metadata"]["mechanism"] == "toy.yaml"
    assert cases[0]["metadata"]["params"]["T0"] == pytest.approx(cases[0]["initial_state"]["T"])

    with pytest.raises(IndexError):
        extract_case_parameters(split_path, case_ids=(10,))
    with pytest.raises(ValueError, match="max_cases"):
        summarize_hdf5_split(split_path, max_cases=0)
    with pytest.raises(ValueError, match="max_cases"):
        summarize_hdf5_split(split_path, max_cases=-1)


def test_json_safe_bytes_0d_3d_and_reordered_species_validation(tmp_path: Path) -> None:
    assert _json_safe(np.array(3.5)) == pytest.approx(3.5)
    assert _json_safe(np.bytes_(b"hello")) == "hello"
    assert _json_safe(b"world") == "world"
    assert _json_safe(np.array([b"a", b"b"])) == ["a", "b"]

    h5_path = tmp_path / "edge.h5"
    with h5py.File(h5_path, "w") as h5:
        h5.attrs["schema"] = np.bytes_(b"simulation-record-split-v0")
        h5.attrs["simulator"] = np.bytes_(b"edge_sim")
        h5.attrs["split"] = np.bytes_(b"test")
        cases = h5.create_group("cases")
        c0 = cases.create_group("case_00")
        c0.attrs["metadata"] = json.dumps({"species": ["A", "B"]}).encode("utf-8")
        c0_consts = c0.create_group("constants")
        c0_consts.attrs["scalar_arr"] = np.array(42.0)
        c0_consts.create_dataset("label", data=np.bytes_(b"fixed"))
        c0_fields = c0.create_group("fields")
        c0_fields.create_dataset("scalar_f", data=np.array(7.5))
        c0_fields.create_dataset("X", data=np.ones((2, 3, 2), dtype=np.float64))

    summary = summarize_hdf5_split(h5_path)
    assert summary["schema"] == "simulation-record-split-v0"
    assert summary["simulator"] == "edge_sim"
    assert summary["split"] == "test"
    extracted = extract_case_parameters(h5_path, case_ids=("case_00",))
    assert extracted[0]["constants"]["scalar_arr"] == pytest.approx(42.0)
    assert extracted[0]["constants"]["label"] == "fixed"
    assert extracted[0]["initial_state"]["scalar_f"] == pytest.approx(7.5)
    assert extracted[0]["initial_state"]["X"] == {"A": 1.0, "B": 1.0}
    json.dumps(extracted, allow_nan=False)

    # Reordered species labels in a second case must fail loudly instead of silently mixing channels
    with h5py.File(h5_path, "a") as h5:
        c1 = h5["cases"].create_group("case_01")
        c1.attrs["metadata"] = json.dumps({"species": ["B", "A"]})
        c1.create_group("fields").create_dataset("X", data=np.ones((2, 3, 2), dtype=np.float64))
    with pytest.raises(ValueError, match="Inconsistent species labels"):
        summarize_hdf5_split(h5_path)


def test_summarize_run_provenance_and_cli(tmp_path: Path) -> None:
    sim = _ToySpeciesSimulator()
    gen = SimulationDatasetGenerator(sim, tmp_path / "data", seed=7)
    gen.save_split("test", gen.generate_split("test", n_cases=3, seed=7), overwrite=True)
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
        selected_test_case_ids=("case_00",),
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

    run_summary = summarize_run_provenance(
        ctx.paths.run_dir, test_split=split_path, max_cases=1, top_k=2
    )
    assert run_summary["hardware"]["total_ram_bytes"] > 0
    assert run_summary["training_metadata"]["executed_epochs"] == 15
    assert len(run_summary["selected_test_cases"]) == 1
    assert run_summary["selected_test_cases"][0]["case_id"] == 0
    assert run_summary["test_split_summary"]["inspected_cases"] == 1
    assert len(run_summary["test_split_summary"]["species_activity"]["X"]["top_active_species"]) == 2

    out_json = tmp_path / "out.json"
    inspect_main(
        [
            "--run-dir",
            str(ctx.paths.run_dir),
            "--split",
            str(split_path),
            "--max-cases",
            "1",
            "--top-k",
            "2",
            "--case-ids",
            "case_00",
            "--out",
            str(out_json),
        ]
    )
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert "run" in parsed and "cases" in parsed
    assert parsed["run"]["test_split_summary"]["inspected_cases"] == 1
    assert len(parsed["run"]["test_split_summary"]["species_activity"]["X"]["top_active_species"]) == 2
    assert parsed["cases"][0]["case_id"] == 0

    with pytest.raises(SystemExit):
        inspect_main(["--run-dir", str(ctx.paths.run_dir), "--case-ids", "0"])


def test_inspect_provenance_edge_cases_noncontiguous_unobserved_and_missing_species(
    tmp_path: Path,
) -> None:
    # 1. Noncontiguous case keys: "case_02" must resolve to "case_0002", not positional index 2.
    gapped = tmp_path / "gapped.h5"
    with h5py.File(gapped, "w") as h5:
        cases = h5.create_group("cases")
        for num, temp in ((0, 900.0), (2, 1100.0), (3, 1300.0)):
            grp = cases.create_group(f"case_{num:04d}")
            grp.create_group("coords").create_dataset("t", data=np.array([0.0, 1.0]))
            grp.create_group("fields").create_dataset("T", data=np.array([temp, temp + 10.0]))
            grp.create_group("constants").create_dataset("T0", data=np.array(temp))
    resolved = extract_case_parameters(gapped, ["case_02"])
    assert len(resolved) == 1
    assert resolved[0]["case_key"] == "case_0002"
    assert resolved[0]["constants"]["T0"] == pytest.approx(1100.0)
    with pytest.raises(KeyError):
        extract_case_parameters(gapped, ["case_01"])

    # 2. All-NaN species channel is counted as unobserved, not inactive.
    nan_split = tmp_path / "nan_species.h5"
    with h5py.File(nan_split, "w") as h5:
        cases = h5.create_group("cases")
        grp = cases.create_group("case_0000")
        grp.create_group("coords").create_dataset("t", data=np.array([0.0, 1.0]))
        x_vals = np.array([[0.1, 0.2, np.nan], [0.5, 0.2, np.nan]], dtype=np.float64)
        grp.create_group("fields").create_dataset("X", data=x_vals)
        grp.attrs["metadata"] = json.dumps({"species": ["A", "B", "C"]})
    summary = summarize_hdf5_split(nan_split, activity_threshold=1.0e-6)
    sp = summary["species_activity"]["X"]
    assert sp["total_species"] == 3
    assert sp["observed_species"] == 2
    assert sp["unobserved_species_count"] == 1
    assert sp["active_by_range_count"] == 1
    assert sp["inactive_by_range_count"] == 1
    assert sp["active_by_range_fraction"] == pytest.approx(0.5)
    assert sp["active_by_range_denominator"] == "observed_species"

    # 3. Missing species metadata on a subsequent case raises ValueError.
    dropped_meta = tmp_path / "dropped_meta.h5"
    with h5py.File(dropped_meta, "w") as h5:
        cases = h5.create_group("cases")
        c0 = cases.create_group("case_0000")
        c0.create_group("coords").create_dataset("t", data=np.array([0.0, 1.0]))
        c0.create_group("fields").create_dataset("X", data=np.ones((2, 2)))
        c0.attrs["metadata"] = json.dumps({"species": ["A", "B"]})
        c1 = cases.create_group("case_0001")
        c1.create_group("coords").create_dataset("t", data=np.array([0.0, 1.0]))
        c1.create_group("fields").create_dataset("X", data=np.ones((2, 2)))
    with pytest.raises(ValueError, match="Missing or mismatched species metadata"):
        summarize_hdf5_split(dropped_meta)
