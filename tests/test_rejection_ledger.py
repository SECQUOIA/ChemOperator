"""Tests for SimulationDatasetGenerator structured rejection ledger (#51)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
import pytest

from chem_operator.datasets import (
    CaseParameters,
    CaseSimulator,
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


def test_rejection_ledger_persisted_in_hdf5_and_json_with_grid(tmp_path: Path) -> None:
    sim = _FlakySimulator(fail_threshold=0.9, make_case_fail_below=0.2, with_grid=True)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=123)
    records = gen.generate_split("train", n_cases=10, seed=123)
    ledger = gen.rejection_ledger("train")

    # 10 base cases x 2 grid points = 20 attempted
    assert gen.attempted_counts["train"] == 20
    assert len(records) + len(ledger) == 20
    assert len(ledger) > 0
    stages = {entry["stage"] for entry in ledger}
    assert "make_case" in stages and "run_case" in stages

    # Accepted and rejected (base_case_idx, grid_idx) pairs partition the full 10x2 grid
    accepted_pairs = {
        (rec.metadata["base_case_idx"], rec.metadata["grid_idx"]) for rec in records
    }
    rejected_pairs = {(e["base_case_idx"], e["grid_idx"]) for e in ledger}
    assert accepted_pairs.isdisjoint(rejected_pairs)
    assert accepted_pairs | rejected_pairs == {
        (b, g) for b in range(10) for g in range(2)
    }

    # Defensive copy: mutating returned ledger must not alter internal state
    ledger[0]["reason"] = "MUTATED"
    assert gen.rejection_ledger("train")[0]["reason"] != "MUTATED"

    gen.save_split("train", records, overwrite=False)
    h5_path = tmp_path / "flaky_sim_train.h5"
    with h5py.File(h5_path, "r") as h5:
        assert int(h5.attrs["n_cases"]) == len(records)
        assert int(h5.attrs["n_attempted"]) == 20
        assert int(h5.attrs["n_rejected"]) == len(ledger)
        stored = json.loads(h5.attrs["rejections"])
        assert len(stored) == len(ledger)
        assert {e["stage"] for e in stored} == stages

    json_path = gen.write_rejection_ledger("train")
    assert json_path == tmp_path / "flaky_sim_train_rejections.json"
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["n_cases"] == len(records)
    assert saved["n_attempted"] == 20
    assert saved["n_rejected"] == len(ledger)

    with pytest.raises(FileExistsError):
        gen.write_rejection_ledger("train", overwrite=False)

    custom_path = tmp_path / "custom" / "ledger.json"
    written = gen.write_rejection_ledger("train", path=custom_path, overwrite=False)
    assert written == custom_path
    assert json.loads(custom_path.read_text(encoding="utf-8"))["n_attempted"] == 20
    # Overwriting an existing ledger file succeeds when overwrite=True
    rewritten = gen.write_rejection_ledger("train", path=custom_path, overwrite=True)
    assert rewritten == custom_path
    assert json.loads(custom_path.read_text(encoding="utf-8"))["n_cases"] == len(records)

    with pytest.raises(KeyError, match="unknown_split"):
        gen.write_rejection_ledger("unknown_split")


def test_save_split_binds_ledger_to_exact_records_across_regenerations(tmp_path: Path) -> None:
    """Generating the same split twice and saving the first list must preserve the first ledger."""
    sim = _FlakySimulator(fail_threshold=0.5)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=1)
    records_a = gen.generate_split("train", n_cases=8, seed=10)
    ledger_a = gen.rejection_ledger("train")

    _records_b = gen.generate_split("train", n_cases=4, seed=99)
    assert gen.attempted_counts["train"] == 4

    gen.save_split("train", records_a, overwrite=False)
    with h5py.File(tmp_path / "flaky_sim_train.h5", "r") as h5:
        assert int(h5.attrs["n_cases"]) == len(records_a)
        assert int(h5.attrs["n_attempted"]) == 8
        assert int(h5.attrs["n_rejected"]) == len(ledger_a)
        stored = json.loads(h5.attrs["rejections"])
        assert all(entry["seed"] == 10 for entry in stored)

    # Explicit contradictory n_attempted raises even on bound records
    with pytest.raises(ValueError, match="n_attempted"):
        gen.save_split("train", records_a, overwrite=True, n_attempted=999)

    # Explicit rejections and matching n_attempted succeed; mismatched raises
    custom_rej = [{"split": "train", "reason": "manual"}]
    gen.save_split(
        "train",
        list(records_a[:1]),
        overwrite=True,
        rejections=custom_rej,
        n_attempted=2,
    )
    with h5py.File(tmp_path / "flaky_sim_train.h5", "r") as h5:
        assert int(h5.attrs["n_attempted"]) == 2
        assert int(h5.attrs["n_rejected"]) == 1
        assert json.loads(h5.attrs["rejections"]) == custom_rej
    with pytest.raises(ValueError, match="n_attempted"):
        gen.save_split(
            "train",
            list(records_a[:1]),
            overwrite=True,
            rejections=custom_rej,
            n_attempted=5,
        )

    # Saving an externally constructed list (even after discarding earlier results
    # so CPython can reuse list object IDs) must never inherit stale rejections
    discarded_count = len(gen.generate_split("train", n_cases=6, seed=77))
    sample_record = records_a[0]
    external = [sample_record for _ in range(discarded_count)]
    gen.save_split("train", external, overwrite=True)
    with h5py.File(tmp_path / "flaky_sim_train.h5", "r") as h5:
        assert int(h5.attrs["n_cases"]) == discarded_count
        assert int(h5.attrs["n_attempted"]) == discarded_count
        assert int(h5.attrs["n_rejected"]) == 0
        assert json.loads(h5.attrs["rejections"]) == []


@pytest.mark.parametrize("threshold", [0.0, 2.0])
def test_rejection_ledger_boundary_all_rejected_and_zero_rejected(
    tmp_path: Path, threshold: float
) -> None:
    sim = _FlakySimulator(fail_threshold=threshold)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=5)
    records = gen.generate_split("valid", n_cases=4, seed=5)
    gen.save_split("valid", records, overwrite=False)
    with h5py.File(tmp_path / "flaky_sim_valid.h5", "r") as h5:
        if threshold == 0.0:
            assert int(h5.attrs["n_cases"]) == 0
            assert int(h5.attrs["n_rejected"]) == 4
            assert int(h5.attrs["n_attempted"]) == 4
        else:
            assert int(h5.attrs["n_cases"]) == 4
            assert int(h5.attrs["n_rejected"]) == 0
            assert int(h5.attrs["n_attempted"]) == 4
            assert json.loads(h5.attrs["rejections"]) == []


def test_mutated_tracked_record_list_requires_explicit_reconciliation(
    tmp_path: Path,
) -> None:
    sim = _FlakySimulator(fail_threshold=0.5)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=42)
    records = gen.generate_split("train", n_cases=10, seed=42)
    assert len(records) >= 2
    assert len(gen.rejection_ledger("train")) >= 1

    # Mutating a tracked list after generation must raise instead of silently dropping rejections.
    records.pop()
    with pytest.raises(ValueError, match="modified after generation"):
        gen.save_split("train", records, overwrite=True)

    # Passing explicit rejections reconciles cleanly.
    explicit_rejections = gen.rejection_ledger("train")
    gen.save_split("train", records, overwrite=True, rejections=explicit_rejections)
    with h5py.File(tmp_path / "flaky_sim_train.h5", "r") as h5:
        assert int(h5.attrs["n_cases"]) == len(records)
        assert int(h5.attrs["n_rejected"]) == len(explicit_rejections)
        assert int(h5.attrs["n_attempted"]) == len(records) + len(explicit_rejections)
