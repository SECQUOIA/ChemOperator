"""Verify all seven problem generators populate consistent units and species metadata in HDF5 (#51)."""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

import cantera as ct
import h5py
import numpy as np
from experiments.cmr.dataset_generator import CMRSim, parse_q2d_grid_csv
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

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.utils import get_mechanism_file


def _assert_units_cover_record(record, expected_units: dict[str, str] | None = None) -> None:
    units = record.metadata["units"]
    assert isinstance(units, dict)
    for key in (*record.coordinates.keys(), *record.fields.keys()):
        assert key in units, f"Missing unit for {key!r} in {sorted(units)}"
        assert isinstance(units[key], str) and units[key]
    if expected_units is not None:
        for key, unit in expected_units.items():
            assert units[key] == unit, f"Expected unit {unit!r} for {key!r}, got {units[key]!r}"


def _roundtrip_hdf5_metadata(sim, record, tmp_path: Path, split: str = "train") -> dict:
    gen = SimulationDatasetGenerator(sim, tmp_path, seed=0)
    gen.save_split(split, [record], overwrite=True)
    with h5py.File(tmp_path / f"{sim.name}_{split}.h5", "r") as h5:
        return json.loads(h5["cases"]["000000"].attrs["metadata"])


def test_cstr_and_non_isothermal_cstr_metadata_and_hdf5_roundtrip(tmp_path: Path) -> None:
    expected_species = list(
        ct.Solution(get_mechanism_file("n-heptane-NUIG-2016.yaml")).species_names
    )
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
    _assert_units_cover_record(rec, {"t": "s", "T": "K", "P": "Pa", "X": "-"})
    assert rec.metadata["gas_species"] == expected_species
    assert NonIsothermalCSTRSim.run_case is CSTRSim.run_case

    stored = _roundtrip_hdf5_metadata(sim, rec, tmp_path)
    assert stored["units"] == rec.metadata["units"]
    assert stored["gas_species"] == expected_species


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
    for sim_cls in (
        PFRLagrangianParticleSim,
        PFRChainOfReactorsSim,
        PFRNonIsothermalChainOfReactorsSim,
    ):
        sim = sim_cls()
        rec = sim.run_case(sim.make_case(params))
        _assert_units_cover_record(rec, {"z": "m", "t": "s", "T": "K", "P": "Pa", "X": "-", "velocity": "m/s"})
        assert rec.metadata["gas_species"] == expected_species
        stored = _roundtrip_hdf5_metadata(sim, rec, tmp_path)
        assert stored["units"] == rec.metadata["units"]
        assert stored["gas_species"] == expected_species


def test_pipe_flow_transient_pipe_and_pfr_heat_metadata_units_and_hdf5(tmp_path: Path) -> None:
    # Steady pipe flow (laminar Re < 2300)
    pipe_sim = HagenPoiseuillePipeFlowSim()
    pipe_rec = pipe_sim.run_case(
        pipe_sim.make_case(
            {
                "radius": 1.0e-3,
                "length": 1.0,
                "dynamic_viscosity": 1.0e-3,
                "density": 1000.0,
                "pressure_drop": 80.0,
                "n_radial_points": 16,
            }
        )
    )
    _assert_units_cover_record(pipe_rec, {"r": "m", "velocity": "m/s"})
    assert _roundtrip_hdf5_metadata(pipe_sim, pipe_rec, tmp_path)["units"] == pipe_rec.metadata["units"]

    # Transient pipe flow
    tpipe_sim = TransientHagenPoiseuillePipeFlowSim()
    tpipe_rec = tpipe_sim.run_case(
        tpipe_sim.make_case(
            {
                "radius": 1.0e-3,
                "length": 1.0,
                "dynamic_viscosity": 1.0e-3,
                "density": 1000.0,
                "pressure_drop": 80.0,
                "n_time_points": 16,
                "n_radial_points": 16,
                "max_fourier_number": 2.0,
                "series_terms": 20,
            }
        )
    )
    _assert_units_cover_record(tpipe_rec, {"t": "s", "r": "m", "velocity": "m/s"})
    assert _roundtrip_hdf5_metadata(tpipe_sim, tpipe_rec, tmp_path)["units"] == tpipe_rec.metadata["units"]

    # PFR with wall conduction
    pfr_heat_sim = PFRHeatSim()
    pfr_heat_rec = pfr_heat_sim.run_case(
        pfr_heat_sim.make_case(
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
    )
    _assert_units_cover_record(
        pfr_heat_rec,
        {"z": "z/L", "r": "r/Ri", "F": "mol/s", "C": "mol/L", "T_gas": "K", "T_solid": "K"},
    )
    assert list(pfr_heat_rec.metadata["species"]) == ["A", "B", "C"]
    stored_pfr_heat = _roundtrip_hdf5_metadata(pfr_heat_sim, pfr_heat_rec, tmp_path)
    assert stored_pfr_heat["units"] == pfr_heat_rec.metadata["units"]
    assert stored_pfr_heat["species"] == ["A", "B", "C"]


def test_q2d_legacy_and_long_csv_units_species_and_hdf5(tmp_path: Path) -> None:
    # 1. Bundled legacy CMR reference
    cmr_sim = CMRSim()
    q2d_rec = cmr_sim.run_case(cmr_sim.make_case({}))
    _assert_units_cover_record(
        q2d_rec,
        {"z": "m", "r": "m", "pressure": "Pa", "velocity_axial": "m/s", "gas_temperature": "K", "Y": "-", "theta": "-"},
    )
    assert q2d_rec.metadata["field_species"]["Y"][:3] == ["CH4", "CO", "O2"]
    stored_cmr = _roundtrip_hdf5_metadata(cmr_sim, q2d_rec, tmp_path)
    assert stored_cmr["units"] == q2d_rec.metadata["units"]

    # 2. Long-CSV parser with dimensional rate, flux, and unrecognized custom columns
    csv_path = tmp_path / "grid.csv"
    csv_path.write_text(
        "axial_index,radial_index,region,z,r,pressure,velocity_axial,gas_temperature,"
        "X_CH4,X_H2,theta_Ni(s),wdot_CH4,sdot_Ni(s),sdot_gas_CH4,axial_flux_CH4,radial_flux_CH4,custom_metric\n"
        "0,0,lumen,0.0,0.0,1e6,0.5,1200.0,0.25,0.0,1.0,-0.1,0.0,-0.01,0.02,0.0,42.0\n"
        "1,0,lumen,0.01,0.0,1e6,0.5,1200.0,0.20,0.1,0.9,-0.2,0.0,-0.02,0.01,0.0,43.0\n",
        encoding="utf-8",
    )
    grid_rec = parse_q2d_grid_csv(csv_path)
    _assert_units_cover_record(
        grid_rec,
        {
            "z": "m",
            "r": "m",
            "region_id": "-",
            "pressure": "Pa",
            "velocity_axial": "m/s",
            "gas_temperature": "K",
            "X": "-",
            "theta": "-",
            "wdot": "kmol/(m^3 s)",
            "sdot": "kmol/(m^2 s)",
            "sdot_gas": "kmol/(m^2 s)",
            "axial_flux": "kg/(m^2 s)",
            "radial_flux": "kg/(m^2 s)",
            "custom_metric": "unknown",
        },
    )
    assert grid_rec.metadata["field_species"]["X"] == ["CH4", "H2"]
    assert grid_rec.metadata["field_species"]["wdot"] == ["CH4"]

    # 3. The solver's manifest spellings are stored in the common spelling;
    #    the raw manifest copy keeps the solver's own strings.
    solver_units = {
        "pressure": "Pa",
        "wdot": "kmol/m^3/s",
        "sdot": "kmol/m^2/s",
        "axial_flux": "kg/m^2/s",
        "radial_flux": "kg/m^2/s",
    }
    manifest_path = tmp_path / "grid_manifest.json"
    manifest_path.write_text(json.dumps({"units": solver_units}), encoding="utf-8")
    manifest_rec = parse_q2d_grid_csv(csv_path, manifest_path=manifest_path)
    assert manifest_rec.metadata["units"] == grid_rec.metadata["units"]
    assert manifest_rec.metadata["manifest"]["units"] == solver_units


def test_packed_bed_metadata_units_exact_species_and_hdf5(tmp_path: Path, monkeypatch) -> None:
    mechfile = get_mechanism_file("ammonia-Ru-Ba-YSZ-CSM-2019.yaml")
    expected_surf = ct.Interface(mechfile, "Ru_surface")
    expected_gas_species = list(expected_surf.adjacent["gas"].species_names)
    expected_surf_species = list(expected_surf.species_names)

    pb_name = "experiments.packed_bed_1d.dataset_generator"
    was_loaded = pb_name in sys.modules
    had_odes = "scikits.odes" in sys.modules
    with monkeypatch.context() as mp:
        injected = False
        if not had_odes:
            try:
                import scikits.odes  # noqa: F401
            except ImportError:
                existing_scikits = sys.modules.get("scikits")
                scikits_pkg = existing_scikits or types.ModuleType("scikits")
                odes_mod = types.ModuleType("scikits.odes")
                odes_mod.dae = lambda *a, **kw: None
                if existing_scikits is None:
                    mp.setitem(sys.modules, "scikits", scikits_pkg)
                mp.setattr(scikits_pkg, "odes", odes_mod, raising=False)
                mp.setitem(sys.modules, "scikits.odes", odes_mod)
                injected = True
        try:
            pb_mod = importlib.reload(importlib.import_module(pb_name))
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

            mp.setattr(pb_mod._PackedBedModel, "solve", _fake_solve)
            pb_rec = pb_sim.run_case(pb_case)
            _assert_units_cover_record(
                pb_rec,
                {"z": "m", "rhou": "kg/(m^2 s)", "P": "Pa", "T": "K", "Y": "-", "X": "-", "Z": "-", "velocity": "m/s"},
            )
            assert list(pb_rec.metadata["gas_species"]) == expected_gas_species
            assert list(pb_rec.metadata["surface_species"]) == expected_surf_species
            stored = _roundtrip_hdf5_metadata(pb_sim, pb_rec, tmp_path)
            assert stored["units"] == pb_rec.metadata["units"]
            assert stored["gas_species"] == expected_gas_species
            assert stored["surface_species"] == expected_surf_species
        finally:
            if injected and not was_loaded:
                sys.modules.pop(pb_name, None)
