"""Tests for SimulationDatasetGenerator structured rejection ledger (#51)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from chem_operator.datasets import (
    CaseParameters,
    CaseSimulator,
    ChemOperatorDataset,
    SimulationDatasetGenerator,
    SimulationRecord,
)
from chem_operator.sampling import Grid, Uniform


class _FlakySimulator(CaseSimulator):
    name = "flaky_sim"

    def __init__(
        self,
        fail_threshold: float = 0.5,
        *,
        make_case_fail_below: float | None = None,
        with_grid: bool = False,
    ) -> None:
        self.fail_threshold = fail_threshold
        self.make_case_fail_below = make_case_fail_below
        self._space: dict[str, Any] = {"x": Uniform(0.0, 1.0)}
        if with_grid:
            self._space["g"] = Grid([1.0, 2.0])

    @property
    def parameter_space(self) -> Mapping[str, Any]:
        return self._space

    def make_case(self, params: Mapping[str, Any]) -> CaseParameters:
        x = float(params["x"])
        if self.make_case_fail_below is not None and x < self.make_case_fail_below:
            raise ValueError(f"Invalid construction parameter: x={x:.4f}")
        return CaseParameters(
            initial_conditions={"x": x},
            geometry={"g": float(params.get("g", 1.0))},
            controls={},
            solver_parameters={},
            mechanism_parameters={},
        )

    def run_case(self, case: CaseParameters) -> SimulationRecord:
        x = case.initial_conditions["x"]
        g = case.geometry["g"]
        if x * g >= self.fail_threshold:
            raise ValueError(f"Admissibility failed: x*g={x * g:.4f} >= {self.fail_threshold}")
        return SimulationRecord(
            coordinates={"z": np.array([0.0, 1.0])},
            fields={"u": np.array([x, g * x])},
            constants={"x": x, "g": g},
            metadata={"units": {"z": "m", "u": "m/s"}},
        )


def _stored_ledger(h5: h5py.File) -> list[dict]:
    return json.loads(h5["rejections"].asstr()[()])


def test_rejection_ledger_records_both_stages_and_is_saved_with_grid(tmp_path: Path) -> None:
    sim = _FlakySimulator(fail_threshold=0.9, make_case_fail_below=0.2, with_grid=True)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=123)
    records = gen.generate_split("train", n_cases=10, seed=123)
    ledger = list(gen.rejections["train"])

    # 10 base cases x 2 grid points = 20 attempted
    assert len(records) + len(ledger) == 20
    assert len(ledger) > 0
    stages = {entry["stage"] for entry in ledger}
    assert stages == {"make_case", "run_case"}

    # Accepted and rejected (base_case_idx, grid_idx) pairs partition the full 10x2 grid
    accepted_pairs = {
        (rec.metadata["base_case_idx"], rec.metadata["grid_idx"]) for rec in records
    }
    rejected_pairs = {(e["base_case_idx"], e["grid_idx"]) for e in ledger}
    assert accepted_pairs.isdisjoint(rejected_pairs)
    assert accepted_pairs | rejected_pairs == {
        (b, g) for b in range(10) for g in range(2)
    }

    gen.save_split("train", records, overwrite=False)
    with h5py.File(tmp_path / "flaky_sim_train.h5", "r") as h5:
        assert int(h5.attrs["n_cases"]) == len(records)
        assert int(h5.attrs["n_attempted"]) == 20
        assert int(h5.attrs["n_rejected"]) == len(ledger)
        assert _stored_ledger(h5) == ledger
        assert "rejections" not in h5.attrs

    # The ledger is consumed by the save, so it cannot describe a later file.
    assert "train" not in gen.rejections


@pytest.mark.parametrize("threshold", [0.0, 2.0])
def test_rejection_ledger_boundary_all_rejected_and_zero_rejected(
    tmp_path: Path, threshold: float
) -> None:
    sim = _FlakySimulator(fail_threshold=threshold)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=5)
    records = gen.generate_split("valid", n_cases=4, seed=5)
    gen.save_split("valid", records, overwrite=False)
    with h5py.File(tmp_path / "flaky_sim_valid.h5", "r") as h5:
        assert int(h5.attrs["n_attempted"]) == 4
        if threshold == 0.0:
            assert int(h5.attrs["n_cases"]) == 0
            assert int(h5.attrs["n_rejected"]) == 4
            assert len(_stored_ledger(h5)) == 4
        else:
            assert int(h5.attrs["n_cases"]) == 4
            assert int(h5.attrs["n_rejected"]) == 0
            assert _stored_ledger(h5) == []


def test_save_split_rejects_records_that_do_not_match_the_ledger(tmp_path: Path) -> None:
    sim = _FlakySimulator(fail_threshold=0.5)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=42)

    records = gen.generate_split("train", n_cases=10, seed=42)
    assert len(records) >= 2 and gen.rejections["train"]
    records.pop()
    with pytest.raises(ValueError, match="rejection ledger"):
        gen.save_split("train", records)

    # Regenerating the split with a different count, then saving the first list.
    first = gen.generate_split("train", n_cases=8, seed=10)
    gen.generate_split("train", n_cases=3, seed=99)
    with pytest.raises(ValueError, match="rejection ledger"):
        gen.save_split("train", first)

    # Dropping the ledger saves the records without one.
    gen.rejections.pop("train")
    gen.save_split("train", first)
    with h5py.File(tmp_path / "flaky_sim_train.h5", "r") as h5:
        assert int(h5.attrs["n_cases"]) == len(first)
        assert "n_attempted" not in h5.attrs and "n_rejected" not in h5.attrs
        assert "rejections" not in h5.attrs and "rejections" not in h5


def test_hand_built_save_writes_no_ledger(tmp_path: Path) -> None:
    sim = _FlakySimulator(fail_threshold=2.0)
    case = sim.make_case({"x": 0.3})
    SimulationDatasetGenerator(sim, tmp_path).save_split("train", [sim.run_case(case)])
    with h5py.File(tmp_path / "flaky_sim_train.h5", "r") as h5:
        assert int(h5.attrs["n_cases"]) == 1
        assert "n_attempted" not in h5.attrs and "n_rejected" not in h5.attrs
        assert "rejections" not in h5.attrs and "rejections" not in h5


def test_loader_ignores_rejections_dataset(tmp_path: Path) -> None:
    sim = _FlakySimulator(fail_threshold=0.5)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=7)
    records = gen.generate_split("train", n_cases=10, seed=7)
    gen.save_split("train", records)

    dataset = ChemOperatorDataset(tmp_path / "flaky_sim_train.h5", coordinate_name="z")
    assert len(dataset.case_names) == len(records)
    assert "rejections" not in dataset.file_attributes
    assert dataset.file_attributes["n_attempted"] == 10
