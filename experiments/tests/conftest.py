"""Temporary HDF5 splits for cross-model orchestration and case-selection tests."""

from functools import lru_cache
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from chem_operator.datasets import SimulationDatasetGenerator, SimulationRecord


def _trajectory_record(sample):
    """Join an existing adapter test's input/output windows into a stored case."""
    return SimulationRecord(
        coordinates={
            name: np.concatenate((value, sample["output_coordinates"][name]))
            for name, value in sample["input_coordinates"].items()
        },
        fields={
            name: np.concatenate((value, sample["output_fields"][name]))
            for name, value in sample["input_fields"].items()
        },
        constants={name: value.numpy() for name, value in sample["constant_inputs"].items()},
        metadata={},
    )


def _records(problem, start):
    """Reuse the small samples/solvers already exercised by each problem's tests."""
    if problem in ("cstr", "pfr", "packed_bed_1d"):
        module = importlib.import_module(
            "test_packed_bed_fno" if problem == "packed_bed_1d" else f"test_{problem}_fno"
        )
        samples = module.source_cases() if problem == "packed_bed_1d" else None
        return [
            _trajectory_record(samples[index % len(samples)] if samples is not None
                               else module.sample(index))
            for index in range(start, start + 3)
        ]
    if problem == "q2d":
        from test_q2d_deeponet import record

        return [record(0.1 * index) for index in range(start, start + 3)]
    if problem == "pfr_heat":
        from test_pfr_heat import PFRHeatSim, _small_case

        simulator = PFRHeatSim()
        return [_small_case(simulator, inlet_temperature=390.0 + index,
                            outer_temperature=315.0 + index)
                for index in range(start, start + 3)]
    if problem in ("pipe_flow", "pipe_flow_transient"):
        if problem == "pipe_flow":
            from test_pipe_flow import HagenPoiseuillePipeFlowSim, _params

            simulator = HagenPoiseuillePipeFlowSim()
            grid = {"n_radial_points": 16}
        else:
            from test_pipe_flow_transient import TransientHagenPoiseuillePipeFlowSim, _params

            simulator = TransientHagenPoiseuillePipeFlowSim()
            grid = {"n_time_points": 8, "n_radial_points": 64}
        records = []
        for index in range(start, start + 3):
            params = _params(pressure_drop=60.0 + 2 * index, **grid)
            record = simulator.run_case(simulator.make_case(params))
            record.metadata["params"] = params
            records.append(record)
        return records
    raise ValueError(f"Unknown test problem: {problem}")


@pytest.fixture(scope="session")
def operator_data_dir(tmp_path_factory):
    """Return a factory for deterministic, three-case splits created on demand.

    All files live under pytest's temporary root; no downloaded or untracked
    ``experiments/tests/data`` directory is needed. Reuse each problem's files
    across the orchestration and max-cases tests in this session.
    """
    root = tmp_path_factory.mktemp("operator_data")

    @lru_cache(maxsize=None)
    def create(problem):
        common = importlib.import_module(f"experiments.{problem}.common")
        directory = root / problem
        generator = SimulationDatasetGenerator(
            SimpleNamespace(name=common.PROBLEM_ID), directory,
        )
        for offset, split in enumerate(("train", "valid", "test")):
            generator.save_split(split, _records(problem, 3 * offset))
        return directory

    return create
