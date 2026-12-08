"""Verify CSTR and PFR dataset generators populate explicit units and species metadata (#51)."""

from __future__ import annotations

import cantera as ct

from experiments.cstr.dataset_generator import CSTRSim
from experiments.pfr.dataset_generator import (
    PFRChainOfReactorsSim,
    PFRLagrangianParticleSim,
)


def test_cstr_record_metadata_contains_units_and_species() -> None:
    sim = CSTRSim()
    case = sim.make_case(
        {
            "phi": 1.0,
            "reactive_fraction": 0.05,
            "T0": 1000.0,
            "P0": ct.one_atm,
            "reactor_volume": 1.0e-3,
            "residence_time": 1.0,
            "pressure_controller_K": 1.0e-6,
            "solve_energy": False,
            "t_final": 0.02,
            "dt": 0.01,
            "adaptive": False,
        }
    )
    record = sim.run_case(case)
    assert record.metadata["units"] == {"t": "s", "T": "K", "P": "Pa", "X": "-"}
    assert isinstance(record.metadata["species"], list)
    assert len(record.metadata["species"]) == record.fields["X"].shape[-1]
    assert "NC7H16" in record.metadata["species"]


def test_pfr_and_pfr_chain_metadata_contain_units_and_species() -> None:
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
    sim_chain = PFRChainOfReactorsSim()
    rec_chain = sim_chain.run_case(sim_chain.make_case(params))
    assert rec_chain.metadata["units"] == {
        "z": "m",
        "t": "s",
        "T": "K",
        "P": "Pa",
        "X": "-",
        "velocity": "m/s",
        "residence_time": "s",
    }
    assert len(rec_chain.metadata["species"]) == rec_chain.fields["X"].shape[-1]

    sim_pfr = PFRLagrangianParticleSim()
    rec_pfr = sim_pfr.run_case(sim_pfr.make_case(params))
    assert rec_pfr.metadata["units"] == {
        "t": "s",
        "z": "m",
        "T": "K",
        "P": "Pa",
        "X": "-",
        "velocity": "m/s",
    }
    assert len(rec_pfr.metadata["species"]) == rec_pfr.fields["X"].shape[-1]
