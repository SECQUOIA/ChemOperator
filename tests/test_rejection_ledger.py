"""Tests for SimulationDatasetGenerator structured rejection ledger (#51)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
import pytest

from chem_operator.datasets import CaseParameters, CaseSimulator, SimulationDatasetGenerator, SimulationRecord
from chem_operator.sampling import Uniform


class _FlakySimulator(CaseSimulator):
    name = "flaky_sim"

    def __init__(self, fail_threshold: float = 0.5) -> None:
        self.fail_threshold = fail_threshold
        self._space = {"x": Uniform(0.0, 1.0)}

    @property
    def parameter_space(self) -> Mapping[str, Any]:
        return self._space

    def make_case(self, params: Mapping[str, Any]) -> CaseParameters:
        return CaseParameters(
            initial_conditions={"x": float(params["x"])},
            geometry={},
            controls={},
            solver_parameters={},
            mechanism_parameters={},
        )

    def run_case(self, case: CaseParameters) -> SimulationRecord:
        x = case.initial_conditions["x"]
        if x >= self.fail_threshold:
            raise ValueError(f"Admissibility failed: x={x:.4f} >= {self.fail_threshold}")
        return SimulationRecord(
            coordinates={"z": np.array([0.0, 1.0])},
            fields={"u": np.array([x, 2.0 * x])},
            constants={"x": x},
            metadata={"units": {"z": "m", "u": "m/s"}},
        )


def test_rejection_ledger_persisted_in_hdf5_and_json(tmp_path: Path) -> None:
    sim = _FlakySimulator(fail_threshold=0.5)
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=123)
    records = gen.generate_split("train", n_cases=10, seed=123)
    ledger = gen.rejection_ledger("train")

    assert len(records) + len(ledger) == 10
    assert len(ledger) > 0
    assert gen.attempted_counts["train"] == 10

    for entry in ledger:
        assert entry["split"] == "train"
        assert entry["seed"] == 123
        assert entry["exception_type"] == "ValueError"
        assert "Admissibility failed" in entry["reason"]
        assert entry["params"]["x"] >= 0.5

    gen.save_split("train", records, overwrite=False)
    h5_path = tmp_path / "flaky_sim_train.h5"
    with h5py.File(h5_path, "r") as h5:
        assert int(h5.attrs["n_cases"]) == len(records)
        assert int(h5.attrs["n_attempted"]) == 10
        assert int(h5.attrs["n_rejected"]) == len(ledger)
        stored = json.loads(h5.attrs["rejections"])
        assert len(stored) == len(ledger)
        assert stored[0]["exception_type"] == "ValueError"
        assert stored[0]["params"]["x"] == pytest.approx(ledger[0]["params"]["x"])

    json_path = gen.write_rejection_ledger("train")
    assert json_path == tmp_path / "flaky_sim_train_rejections.json"
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["n_attempted"] == 10
    assert saved["n_rejected"] == len(ledger)
    assert len(saved["rejections"]) == len(ledger)

    with pytest.raises(FileExistsError):
        gen.write_rejection_ledger("train", overwrite=False)
