from __future__ import annotations

import cantera as ct
import numpy as np
from experiments.cstr.dataset_generator import CSTRSim
from experiments.packed_bed_1d.dataset_generator import (
    DEFAULT_MECHANISM_FILE_NAME,
    DEFAULT_SURFACE_PHASE_NAME,
    PackedBed1DSim,
)

from chem_operator.datasets import CaseParameters
from chem_operator.utils import get_mechanism_file


def _run_cstr_tutorial_reference(case: CaseParameters) -> tuple[float, float, np.ndarray]:
    # Cantera tutorial:
    # https://cantera.org/dev/examples/python/reactors/continuous_reactor.html
    gas = ct.Solution(get_mechanism_file("n-heptane-NUIG-2016.yaml"))
    gas.TPX = (
        case.initial_conditions["gas/T"],
        case.initial_conditions["gas/P"],
        case.initial_conditions["gas/X"],
    )

    fuel_air_mixture_tank = ct.Reservoir(gas, clone=False)
    exhaust = ct.Reservoir(gas, clone=False)
    stirred_reactor = ct.IdealGasMoleReactor(
        gas,
        energy="off",
        volume=case.geometry["reactor_volume"],
        clone=False,
    )
    mass_flow_controller = ct.MassFlowController(
        upstream=fuel_air_mixture_tank,
        downstream=stirred_reactor,
        mdot=lambda t: stirred_reactor.mass / case.controls["residence_time"],
    )
    ct.PressureController(
        upstream=stirred_reactor,
        downstream=exhaust,
        primary=mass_flow_controller,
        K=case.controls["pressure_controller_K"],
    )

    reactor_network = ct.ReactorNet([stirred_reactor])
    t = 0.0
    while t < case.solver_parameters["t_final"]:
        t = reactor_network.step()

    phase = stirred_reactor.phase
    return phase.T, phase.P, phase.X.copy()


def test_cstr_matches_continuous_reactor_tutorial_case():
    tutorial_case = CaseParameters(
        initial_conditions={
            "gas/T": 925,
            "gas/P": 1.046138 * ct.one_atm,
            "gas/X": {"NC7H16": 0.005, "O2": 0.0275, "HE": 0.9675},
        },
        geometry={
            "reactor_volume": 30.5 * (1e-2) ** 3,
        },
        controls={
            "residence_time": 2,
            "pressure_controller_K": 1e-6,
        },
        solver_parameters={
            "t_final": 50.0,
            "dt": None,
            "adaptive": True,
        },
        mechanism_parameters={},
    )

    tutorial_T, tutorial_P, tutorial_X = _run_cstr_tutorial_reference(tutorial_case)
    record = CSTRSim().run_case(tutorial_case)

    assert record.coordinates["t"][-1] >= tutorial_case.solver_parameters["t_final"]
    np.testing.assert_allclose(record.fields["T"][-1], tutorial_T, rtol=1e-10)
    np.testing.assert_allclose(record.fields["P"][-1], tutorial_P, rtol=1e-10)
    np.testing.assert_allclose(record.fields["X"][-1], tutorial_X, rtol=1e-8, atol=1e-14)


def test_packed_bed_tutorial_case_satisfies_conservation_laws():
    """Run the Cantera 1D packed-bed tutorial case and check conservation laws along the bed.

    Cantera tutorial (samples/python/reactors/1D_packed_bed.py):
    https://cantera.org/dev/examples/python/reactors/1D_packed_bed.html

    This test does not compare against the tutorial's printed final state, because the
    tutorial has three defects that PackedBed1DSim fixes:

    - The H2 membrane source is subtracted from the H2 species residual without the
      1 / rhou factor the other sources get, and it is missing from the Y * continuity
      term. Permeation is several hundred times too weak and the mass fractions stop
      summing to one.
    - The wall convection term carries an extra factor 2 * pi * R, which makes wall
      heating about 32x too weak. The tutorial's outlet is 685 K; the fixed model
      reaches the 723 K wall temperature.
    - Use-case specific: IDA runs without tstop, so the tutorial's last point is z = 0.050234, past L = 0.05.
    """
    tutorial_case = CaseParameters(
        initial_conditions={
            "gas/T": 673.0,
            "gas/P": 5e5,
            "gas/X": {"NH3": 0.99, "AR": 0.01},
        },
        geometry={
            "length": 5e-2,
            "radius": 5e-3,
            "porosity": 0.5,
            "tortuosity": 2.0,
            "particle_diameter": 3.37e-4,
            "specific_surface_area": 3.5e6,
        },
        controls={
            "inlet_velocity": 0.001,
            "wall_temperature": 723.0,
            "heat_transfer_coefficient": 1e2,
            "solve_energy": True,
            "membrane_present": True,
            "membrane_permeability": 1e-15,
            "membrane_thickness": 3e-6,
            "membrane_species": "H2",
            "sweep_pressure": 1e5,
        },
        solver_parameters={
            "first_step_size": 1e-15,
            "atol": 1e-14,
            "rtol": 1e-6,
            "max_steps": 8000,
        },
        mechanism_parameters={
            "inlet_nh3_mole_fraction": 0.99,
            "diluent_species": "AR",
        },
    )
    simulator = PackedBed1DSim()
    record = simulator.run_case(tutorial_case)
    z = record.coordinates["z"]
    rhou, P, T, Y = (record.fields[key] for key in ("rhou", "P", "T", "Y"))

    gas = ct.Interface(
        get_mechanism_file(DEFAULT_MECHANISM_FILE_NAME), DEFAULT_SURFACE_PHASE_NAME
    ).adjacent["gas"]
    W = gas.molecular_weights
    h2 = gas.species_index("H2")

    def element_flux(element: str) -> np.ndarray:
        """Molar flux of one element [kmol / (m^2 s)] at every z."""
        atoms = np.array([gas.n_atoms(k, element) for k in range(gas.n_species)])
        return rhou * (Y @ (atoms / W))

    assert z[0] == 0.0
    assert z[-1] == tutorial_case.geometry["length"]
    np.testing.assert_allclose(Y.sum(axis=1), 1.0, rtol=0.0, atol=1e-10)

    # Only H2 crosses the membrane, so N and Ar fluxes stay at their inlet values.
    for element in ("N", "Ar"):
        flux = element_flux(element)
        np.testing.assert_allclose(flux, flux[0], rtol=1e-5, atol=0.0)

    # All mass gained or lost is H2: the H flux changes by 2 / W_H2 per kg of rhou.
    d_H = element_flux("H") - element_flux("H")[0]
    d_rhou = rhou - rhou[0]
    np.testing.assert_allclose(
        d_H, 2.0 / W[h2] * d_rhou, rtol=0.0, atol=1e-4 * np.abs(d_H).max()
    )

    # H2 enters from the 1e5 Pa sweep near the inlet, then leaves once NH3
    # decomposition raises its partial pressure above the sweep pressure.
    assert rhou.max() > rhou[0]
    assert rhou[-1] < rhou[0]

    # Energy: the change in total enthalpy flux rhou * h equals the wall heat plus
    # the enthalpy carried by permeating H2 at the local temperature.
    h = np.empty_like(T)
    h_H2 = np.empty_like(T)
    for i in range(len(z)):
        gas.TPY = T[i], P[i], Y[i]
        h[i] = gas.enthalpy_mass
        h_H2[i] = gas.partial_molar_enthalpies[h2] / W[h2]
    q_wall = (
        (2.0 / tutorial_case.geometry["radius"])
        * tutorial_case.controls["heat_transfer_coefficient"]
        * (tutorial_case.controls["wall_temperature"] - T)
    )
    enthalpy_change = rhou * h - rhou[0] * h[0]
    sources = np.concatenate(
        [
            [0.0],
            np.cumsum(
                0.5 * (q_wall[1:] + q_wall[:-1]) * np.diff(z)
                + 0.5 * (h_H2[1:] + h_H2[:-1]) * np.diff(rhou)
            ),
        ]
    )
    np.testing.assert_allclose(
        enthalpy_change, sources, rtol=0.0, atol=1e-3 * np.abs(enthalpy_change).max()
    )
    np.testing.assert_allclose(
        T[-1], tutorial_case.controls["wall_temperature"], rtol=0.0, atol=1e-3
    )
