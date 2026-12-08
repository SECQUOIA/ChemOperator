"""Regression tests for PFR-chain z=0 inlet storage, T0 constant, and outlet coverage (#50)."""

from __future__ import annotations

from pathlib import Path

import cantera as ct
import numpy as np
import torch

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.models import fit_zscore_normalizer
from experiments.pfr import common as pfr_common
from experiments.pfr import fno as pfr_fno
from experiments.pfr.dataset_generator import PFRChainOfReactorsSim


def _sample_params(*, n_steps: int = 20) -> dict[str, float | int]:
    return {
        "T0": 1300.0,
        "P0": ct.one_atm,
        "phi": 0.8,
        "ar_o2_ratio": 0.04,
        "u0": 0.006,
        "length": 1.5e-7,
        "area": 1.0e-4,
        "n_steps": n_steps,
        "pressure_controller_K": 1.0e-12,
        "max_time_step": 1.0e-3,
    }


def test_pfr_record_starts_at_zero_inlet_and_reaches_outlet_under_stride():
    sim = PFRChainOfReactorsSim()
    case = sim.make_case(_sample_params(n_steps=20))
    record = sim.run_case(case)
    z = record.coordinates["z"]
    expected_z = np.linspace(0.0, 1.5e-7, 21)
    assert np.allclose(z, expected_z, rtol=1.0e-12, atol=1.0e-18)
    assert np.isclose(record.fields["T"][0], 1300.0, rtol=1.0e-12, atol=1.0e-12)
    assert np.isclose(record.fields["P"][0], ct.one_atm, rtol=1.0e-12, atol=1.0e-12)
    assert np.isclose(record.fields["velocity"][0], 0.006, rtol=1.0e-12, atol=1.0e-15)
    assert np.isclose(record.fields["t"][0], 0.0, atol=1.0e-18)
    assert np.isclose(record.fields["residence_time"][0], 0.0, atol=1.0e-18)
    assert np.isclose(record.constants["T0"], 1300.0, rtol=1.0e-12, atol=1.0e-12)

    # Verify prescribed inlet species composition X[0] matches case initial condition
    gas = ct.Solution(sim.mechanism_file_name)
    gas.TPX = (
        case.initial_conditions["gas/T"],
        case.initial_conditions["gas/P"],
        case.initial_conditions["gas/X"],
    )
    assert np.allclose(record.fields["X"][0], gas.X, rtol=1.0e-12, atol=1.0e-15)
    assert set(pfr_common.CONSTANTS) <= set(record.constants)
    assert set(pfr_common.FIELDS) <= set(record.fields)

    strided_z = z[:: pfr_common.COORDINATE_STRIDE]
    assert np.allclose(strided_z, np.linspace(0.0, 1.5e-7, 6), rtol=1.0e-12, atol=1.0e-18)


def test_pfr_constants_include_prescribed_inlet_temperature_and_grid_points_cover_outlet():
    assert "T0" in pfr_common.CONSTANTS
    # 200 cells + inlet z=0 gives 201 stored points; stride 4 gives 51 points covering [0, L].
    assert len(range(0, 201, pfr_common.COORDINATE_STRIDE)) == pfr_fno.GRID_POINTS == 51


def test_pfr_hdf5_roundtrip_through_raw_dataset_and_adapters(tmp_path: Path):
    """Verify generated PFR HDF5 splits load cleanly through raw_dataset, DeepONetAdapter, and PFRFNOAdapter."""
    sim = PFRChainOfReactorsSim()
    records = [
        sim.run_case(sim.make_case({**_sample_params(n_steps=200), "T0": t0}))
        for t0 in (1280.0, 1320.0)
    ]
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split("train", records, overwrite=False)

    raw = pfr_common.raw_dataset(tmp_path, "train")
    try:
        sample = raw[0]
        assert np.allclose(
            sample["input_coordinates"]["z"].numpy(), [0.0], rtol=1.0e-12, atol=1.0e-18
        )
        out_z = sample["output_coordinates"]["z"].numpy()
        assert len(out_z) == pfr_fno.GRID_POINTS - 1 == 50
        assert np.isclose(out_z[-1], 1.5e-7, rtol=1.0e-12, atol=1.0e-18)
        assert np.isclose(
            float(sample["input_fields"]["T"][0]), 1280.0, rtol=1.0e-6, atol=1.0e-6
        )
        assert np.isclose(
            float(sample["constant_inputs"]["T0"]), 1280.0, rtol=1.0e-6, atol=1.0e-6
        )

        normalizer = fit_zscore_normalizer(
            torch.utils.data.DataLoader(raw, batch_size=None, shuffle=False),
            pfr_common.FIELDS,
            pfr_common.CONSTANTS,
        )
        don_adapter = pfr_common.adapter(raw, normalizer)
        don_item = don_adapter[0]
        assert don_item["coordinate"].shape[0] == pfr_fno.GRID_POINTS == 51

        fno_adapter = pfr_fno.PFRFNOAdapter(raw, normalizer)
        fno_item = fno_adapter[0]
        assert fno_item["x"].shape == (20, 51)
        assert fno_item["y"].shape == (13, 51)
        assert np.allclose(
            fno_item["z"].numpy(), np.linspace(0.0, 1.5e-7, 51), rtol=1.0e-6, atol=1.0e-18
        )
    finally:
        raw.close()
