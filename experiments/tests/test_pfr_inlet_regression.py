"""Regression tests for PFR-chain z=0 inlet storage, T0 constant, and outlet coverage (#50)."""

from __future__ import annotations

import cantera as ct
import numpy as np

from experiments.pfr import common as pfr_common
from experiments.pfr import fno as pfr_fno
from experiments.pfr.dataset_generator import PFRChainOfReactorsSim


def test_pfr_record_starts_at_zero_inlet_and_reaches_outlet_under_stride():
    sim = PFRChainOfReactorsSim()
    case = sim.make_case(
        {
            "T0": 1300.0,
            "P0": ct.one_atm,
            "phi": 0.8,
            "ar_o2_ratio": 0.04,
            "u0": 0.006,
            "length": 1.5e-7,
            "area": 1.0e-4,
            "n_steps": 20,
            "pressure_controller_K": 1.0e-12,
            "max_time_step": 1.0e-3,
        }
    )
    record = sim.run_case(case)
    z = record.coordinates["z"]
    assert len(z) == 21
    assert np.isclose(z[0], 0.0, atol=1.0e-18)
    assert np.isclose(z[-1], 1.5e-7, rtol=1.0e-12)
    assert np.isclose(record.fields["T"][0], 1300.0, atol=1.0e-6)
    assert np.isclose(record.fields["P"][0], ct.one_atm, rtol=1.0e-9)
    assert np.isclose(record.fields["velocity"][0], 0.006, rtol=1.0e-9)
    assert np.isclose(record.fields["t"][0], 0.0, atol=1.0e-18)
    assert np.isclose(record.fields["residence_time"][0], 0.0, atol=1.0e-18)
    assert np.isclose(record.constants["T0"], 1300.0, rtol=1.0e-12)

    strided_z = z[:: pfr_common.COORDINATE_STRIDE]
    assert np.isclose(strided_z[0], 0.0, atol=1.0e-18)
    assert np.isclose(strided_z[-1], 1.5e-7, rtol=1.0e-12)


def test_pfr_constants_include_prescribed_inlet_temperature_and_grid_points_cover_outlet():
    assert "T0" in pfr_common.CONSTANTS
    # 200 cells + inlet z=0 gives 201 stored points; stride 4 gives 51 points covering [0, L].
    assert len(range(0, 201, pfr_common.COORDINATE_STRIDE)) == pfr_fno.GRID_POINTS == 51
