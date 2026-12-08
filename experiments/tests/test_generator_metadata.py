"""Verify all seven problem generators populate consistent units and species metadata in HDF5 (#51)."""

from __future__ import annotations

import json
from pathlib import Path

import cantera as ct
import h5py
import numpy as np
import pytest

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.utils import get_mechanism_file
from experiments.cstr.dataset_generator import CSTRSim, NonIsothermalCSTRSim
from experiments.pfr.dataset_generator import (
    PFRChainOfReactorsSim,
    PFRLagrangianParticleSim,
    PFRNonIsothermalChainOfReactorsSim,
)
from experiments.pfr_heat.dataset_generator import PFRHeatSim
from experiments.pipe_flow.dataset_generator import HagenPoiseuillePipeFlowSim
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)
from experiments.q2d.dataset_generator import CMRSim


def _assert_units_cover_record(record) -> None:
    units = record.metadata["units"]
    assert isinstance(units, dict)
    for key in (*record.coordinates.keys(), *record.fields.keys()):
        assert key in units, f"Missing unit for {key!r} in {sorted(units)}"
        assert isinstance(units[key], str) and units[key]


def test_cstr_and_non_isothermal_cstr_metadata_and_hdf5_roundtrip(tmp_path: Path) -> None:
    expected_species = list(ct.Solution(get_mechanism_file("n-heptane-NUIG-2016.yaml")).species_names)
    params = {
        "phi": 1.0,
        "reactive_fraction": 0.05,
        "T0": 1000.0,
        "P0": ct.one_atm,
        "reactor_volume": 1.0e-3,
        "residence_time": 1.0,
        "pressure_controller_K": 1.0e-6,
        "solve_energy": True,
        "ambient_temperature": 300.0,
        "wall_area": 1.0e-2,
        "heat_transfer_coefficient": 10.0,
        "t_final": 0.02,
        "dt": 0.01,
        "adaptive": False,
    }
    sim = CSTRSim()
    rec = sim.run_case(sim.make_case(params))
    _assert_units_cover_record(rec)
    assert rec.metadata["species"] == expected_species

    # NonIsothermalCSTRSim inherits run_case and preserves identical schema
    assert NonIsothermalCSTRSim.run_case is CSTRSim.run_case

    # HDF5 round-trip verification
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split("train", [rec], overwrite=False)
    with h5py.File(tmp_path / "cstr_train.h5", "r") as h5:
        stored_meta = json.loads(h5["cases"]["000000"].attrs["metadata"])
        assert stored_meta["units"] == rec.metadata["units"]
        assert stored_meta["species"] == expected_species


def test_pfr_variants_metadata_exact_species_order_and_hdf5(tmp_path: Path) -> None:
    expected_species = list(ct.Solution("h2o2.yaml").species_names)
    params = {
        "T0": 1300.0,
        "P0": ct.one_atm,
        "phi": 0.8,
        "ar_o2_ratio": 0.04,
        "u0": 0.006,
        "length": 1.5e-7,
        "area": 1.0e-4,
        "n_steps": 5,
        "pressure_controller_K": 1.0e-12,
        "max_time_step": 1.0e-3,
    }
    for sim_cls in (PFRLagrangianParticleSim, PFRChainOfReactorsSim, PFRNonIsothermalChainOfReactorsSim):
        sim = sim_cls()
        rec = sim.run_case(sim.make_case(params))
        _assert_units_cover_record(rec)
        assert rec.metadata["species"] == expected_species

    sim_chain = PFRChainOfReactorsSim()
    rec_chain = sim_chain.run_case(sim_chain.make_case(params))
    gen = SimulationDatasetGenerator(sim_chain, tmp_path, seed=0)
    gen.save_split("test", [rec_chain], overwrite=False)
    with h5py.File(tmp_path / "pfr_chain_test.h5", "r") as h5:
        stored_meta = json.loads(h5["cases"]["000000"].attrs["metadata"])
        assert stored_meta["units"] == rec_chain.metadata["units"]
        assert stored_meta["species"] == expected_species


def test_pipe_flow_transient_pipe_and_pfr_heat_metadata_units() -> None:
    # Steady pipe flow (laminar Re < 2300)
    pipe_sim = HagenPoiseuillePipeFlowSim()
    pipe_case = pipe_sim.make_case(
        {
            "radius": 1.0e-3,
            "length": 1.0,
            "dynamic_viscosity": 1.0e-3,
            "density": 1000.0,
            "pressure_drop": 80.0,
            "n_radial_points": 16,
        }
    )
    pipe_rec = pipe_sim.run_case(pipe_case)
    _assert_units_cover_record(pipe_rec)

    # Transient pipe flow
    tpipe_sim = TransientHagenPoiseuillePipeFlowSim(series_terms=20)
    tpipe_case = tpipe_sim.make_case(
        {
            "radius": 1.0e-3,
            "length": 1.0,
            "dynamic_viscosity": 1.0e-3,
            "density": 1000.0,
            "pressure_drop": 80.0,
            "n_time_points": 16,
            "n_radial_points": 16,
            "max_fourier_number": 2.0,
        }
    )
    tpipe_rec = tpipe_sim.run_case(tpipe_case)
    _assert_units_cover_record(tpipe_rec)

    # PFR with wall conduction
    pfr_heat_sim = PFRHeatSim()
    pfr_heat_case = pfr_heat_sim.make_case(
        {
            "inlet_flow_a": 80.0,
            "inlet_concentration_a": 0.075,
            "inlet_temperature": 390.0,
            "outer_temperature": 320.0,
            "volumetric_heat_transfer": 4000.0,
            "wall_aspect_ratio_sq": 0.2,
            "interface_biot": 1.5,
            "inner_radius": 1.0,
            "outer_radius": 2.0,
            "n_axial_points": 9,
            "n_radial_points": 7,
            "tolerance": 1.0e-4,
            "max_nodes": 5000,
        }
    )
    pfr_heat_rec = pfr_heat_sim.run_case(pfr_heat_case)
    _assert_units_cover_record(pfr_heat_rec)
    assert list(pfr_heat_rec.metadata["species"]) == ["A", "B", "C"]


def test_packed_bed_and_q2d_metadata_units_and_species(monkeypatch) -> None:
    # 1. Q2D CMR simulator (bundled tutorial reference runs without Docker)
    cmr_sim = CMRSim()
    q2d_rec = cmr_sim.run_case(cmr_sim.make_case({}))
    _assert_units_cover_record(q2d_rec)
    assert "field_species" in q2d_rec.metadata and len(q2d_rec.metadata["field_species"]) >= 1

    # 2. Packed-bed 1D simulator metadata check via deterministic solve stub
    import importlib
    import sys
    import types

    injected = False
    if "scikits.odes" not in sys.modules:
        try:
            import scikits.odes  # noqa: F401
        except ImportError:
            scikits_pkg = types.ModuleType("scikits")
            odes_mod = types.ModuleType("scikits.odes")
            odes_mod.dae = lambda *a, **kw: None
            scikits_pkg.odes = odes_mod
            sys.modules["scikits"] = scikits_pkg
            sys.modules["scikits.odes"] = odes_mod
            injected = True
    try:
        pb_mod = importlib.reload(importlib.import_module("experiments.packed_bed_1d.dataset_generator"))
        pb_sim = pb_mod.PackedBed1DSim()
        pb_case = pb_sim.make_case(
            {
                "T0": 673.15,
                "P0": 5.0e5,
                "inlet_velocity": 1.5e-3,
                "inlet_nh3_mole_fraction": 0.985,
                "wall_temperature": 723.0,
                "diluent_species": "AR",
                "length": 5.0e-2,
                "radius": 5.0e-3,
                "porosity": 0.5,
                "tortuosity": 2.0,
                "particle_diameter": 3.37e-4,
                "specific_surface_area": 3.5e6,
                "heat_transfer_coefficient": 1.0e2,
                "solve_energy": True,
                "membrane_present": False,
                "membrane_permeability": 1.0e-15,
                "membrane_thickness": 3.0e-6,
                "membrane_species": "H2",
                "sweep_pressure": 1.0e5,
                "first_step_size": 1.0e-15,
                "atol": 1.0e-14,
                "rtol": 1.0e-6,
                "max_steps": 100,
            }
        )
        def _fake_solve(self):
            y0, _ = self.initial_state()
            return np.array([0.0, self.length]), np.vstack([y0, y0])

        monkeypatch.setattr(pb_mod._PackedBedModel, "solve", _fake_solve)
        pb_rec = pb_sim.run_case(pb_case)
        _assert_units_cover_record(pb_rec)
        assert len(pb_rec.metadata["gas_species"]) == pb_rec.fields["X"].shape[-1]
        assert len(pb_rec.metadata["surface_species"]) == pb_rec.fields["Z"].shape[-1]
    finally:
        if injected:
            sys.modules.pop("scikits.odes", None)
            sys.modules.pop("scikits", None)
