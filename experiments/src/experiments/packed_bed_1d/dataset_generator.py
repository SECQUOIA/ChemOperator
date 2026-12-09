from pathlib import Path
import math
import os
import time
import warnings
from copy import deepcopy
from collections.abc import Mapping
from typing import Any

import cantera as ct
import numpy as np

try:
    from scikits.odes import dae
except ImportError:  # pragma: no cover - optional 'sundials' extra
    dae = None

from chem_operator.utils import get_mechanism_file
from chem_operator.datasets import (
    CaseParameters,
    CaseSimulator,
    SimulationRecord
)
from chem_operator.sampling import ParameterSpec

DEFAULT_MECHANISM_FILE_NAME = "ammonia-Ru-Ba-YSZ-CSM-2019.yaml"
DEFAULT_SURFACE_PHASE_NAME = "Ru_surface"

def _inlet_composition(
    nh3_mole_fraction: float,
    diluent_species: str = "AR",
) -> dict[str, float]:
    return {
        "NH3": nh3_mole_fraction,
        diluent_species: 1.0 - nh3_mole_fraction,
    }


class _PackedBedModel:
    """1D steady heterogeneous catalytic packed-bed DAE model.

    Membrane boundary model (when ``membrane_present=True``):
    ``sweep_pressure`` [Pa] acts as a fixed partial-pressure reservoir of the
    permeating species (default ``H2``). Trans-membrane mass flux follows a
    bidirectional linear permeance law
    ``j = -(permeability / thickness) * (p * X_m - p_sweep) * W_m``
    [kg m^-2 s^-1], where permeability uses Cantera molar units
    [kmol m^-1 s^-1 Pa^-1] (or consistent SI molar units scaled by ``W_m``).
    Permeating gas is assumed to enter or leave at the local bed temperature
    ``T(z)``, so its enthalpy flux cancels in the non-conservative temperature
    balance.
    """

    def __init__(
        self,
        case: CaseParameters,
        mechanism_file_name: str,
        surface_phase_name: str,
    ):
        self.case = case
        self.mechanism_file_name = mechanism_file_name
        self.surface_phase_name = surface_phase_name

        mechfile = get_mechanism_file(mechanism_file_name)
        self.surf = ct.Interface(mechfile, surface_phase_name)
        self.gas = self.surf.adjacent["gas"]

        self.n_gas = self.gas.n_species
        self.n_surf = self.surf.n_species
        self.n_gas_reactions = self.gas.n_reactions

        self.offset_rhou = 0
        self.offset_p = 1
        self.offset_T = 2
        self.offset_Y = 3
        self.offset_Z = self.offset_Y + self.n_gas
        self.n_var = self.offset_Z + self.n_surf

        self.length = float(case.geometry["length"])
        if not math.isfinite(self.length) or self.length <= 0.0:
            raise ValueError(f"Packed-bed length must be finite and positive; got {self.length}.")
        radius = case.geometry["radius"]
        porosity = case.geometry["porosity"]
        tortuosity = case.geometry["tortuosity"]
        particle_diameter = case.geometry["particle_diameter"]

        vol_ratio = porosity / (1 - porosity)
        eff_factor = porosity / tortuosity
        self.B_g = vol_ratio**2 * particle_diameter**2 * eff_factor / 72
        self.area2vol = 2 / radius
        self.D_h = 2 * radius

        self.W_g = self.gas.molecular_weights
        self.As = case.geometry["specific_surface_area"]
        self.phi = porosity
        self.solve_energy = case.controls["solve_energy"]
        self.T_wall = case.controls["wall_temperature"]
        self.h_coeff = case.controls["heat_transfer_coefficient"]
        self.radius = radius

        self.membrane_present = bool(case.controls["membrane_present"])
        if self.membrane_present:
            self.membrane_sp_name = case.controls["membrane_species"]
            self.membrane_sp_ind = self.gas.species_index(self.membrane_sp_name)
            self.p_sweep = float(case.controls["sweep_pressure"])
            self.permeance = (
                float(case.controls["membrane_permeability"])
                / float(case.controls["membrane_thickness"])
            )
        else:
            self.membrane_sp_name = case.controls.get("membrane_species")
            self.membrane_sp_ind = None
            self.p_sweep = 0.0
            self.permeance = 0.0

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        T0 = self.case.initial_conditions["gas/T"]
        P0 = self.case.initial_conditions["gas/P"]
        X0 = self.case.initial_conditions["gas/X"]
        inlet_velocity = self.case.controls["inlet_velocity"]

        self.gas.TPX = T0, P0, X0
        self.surf.TP = T0, P0

        Yk_0 = self.gas.Y
        rhou0 = self.gas.density * inlet_velocity

        self.surf.advance_coverages_to_steady_state()
        Zk_0 = self.surf.coverages

        y0 = np.hstack((rhou0, P0, T0, Yk_0, Zk_0))
        yprime0 = np.zeros(self.n_var)
        res = np.zeros(self.n_var)
        self.residual(0, y0, yprime0, res)

        return y0, -res

    def residual(self, z, y, yPrime, res):
        rhou = y[self.offset_rhou]
        p = y[self.offset_p]
        T = y[self.offset_T]
        Y = y[self.offset_Y : self.offset_Y + self.n_gas]
        Z = y[self.offset_Z : self.offset_Z + self.n_surf]

        drhoudz = yPrime[self.offset_rhou]
        dpdz = yPrime[self.offset_p]
        dTdz = yPrime[self.offset_T]
        dYdz = yPrime[self.offset_Y : self.offset_Y + self.n_gas]

        self.gas.set_unnormalized_mass_fractions(Y)
        self.gas.TP = T, p
        self.surf.set_unnormalized_coverages(Z)
        self.surf.TP = T, p

        coverages = self.surf.coverages
        sdot_g = self.surf.get_net_production_rates("gas")
        sdot_s = self.surf.get_net_production_rates(self.surface_phase_name)
        wdot_g = np.zeros(self.n_gas)
        cp = self.gas.cp_mass
        hk_g = self.gas.partial_molar_enthalpies

        if self.n_gas_reactions > 0:
            wdot_g = self.gas.net_production_rates

        mu = self.gas.viscosity
        rho = self.gas.density

        if self.membrane_present:
            memsp_pres = p * self.gas.X[self.membrane_sp_ind]
            membrane_flux = (
                -self.permeance
                * (memsp_pres - self.p_sweep)
                * self.W_g[self.membrane_sp_ind]
            )
            mem_mass_source = self.area2vol * membrane_flux
        else:
            mem_mass_source = 0.0

        sum_continuity = self.As * np.sum(sdot_g * self.W_g) + self.phi * np.sum(
            wdot_g * self.W_g
        )
        total_continuity = sum_continuity + mem_mass_source
        res[self.offset_rhou] = drhoudz - total_continuity

        species_source = (
            self.phi * np.multiply(wdot_g, self.W_g)
            + self.As * np.multiply(sdot_g, self.W_g)
        )
        if self.membrane_present:
            species_source[self.membrane_sp_ind] += mem_mass_source
        res[self.offset_Y : self.offset_Y + self.n_gas] = (
            dYdz + (Y * total_continuity - species_source) / rhou
        )

        res[self.offset_Z : self.offset_Z + self.n_surf] = sdot_s
        ind_large = np.argmax(coverages)
        res[self.offset_Z + ind_large] = 1 - np.sum(coverages)

        u = rhou / rho
        res[self.offset_p] = dpdz + self.phi * mu * u / self.B_g

        res[self.offset_T] = dTdz
        if self.solve_energy:
            # 4 / D_h = 2 / R = area2vol [m^-1], so conv_term has units W / m^3
            # matching chem_term; permeating gas is assumed at local temperature T,
            # so its enthalpy flux cancels in the non-conservative temperature form.
            conv_term = (4 / self.D_h) * self.h_coeff * (self.T_wall - T)
            chem_term = np.sum(hk_g * (self.phi * wdot_g + self.As * sdot_g))
            res[self.offset_T] -= (conv_term - chem_term) / (rhou * cp)

    @staticmethod
    def _extract_valid_state(state: Any) -> tuple[float, np.ndarray]:
        flag = getattr(state, "flag", 0)
        values = getattr(state, "values", None)
        errors = getattr(state, "errors", None)
        raw_t = getattr(values, "t", None)
        if raw_t is None and errors is not None:
            raw_t = getattr(errors, "t", None)
        message = getattr(state, "message", "")

        if flag is not None and int(flag) < 0:
            raise RuntimeError(
                f"IDA solver failed at z={raw_t} (flag={flag}): {message}"
            )
        if flag is not None and int(flag) == 99:
            warnings.warn(
                f"IDA solver warning at z={raw_t} (flag={flag}): {message}",
                RuntimeWarning,
                stacklevel=3,
            )

        val_t = getattr(values, "t", None)
        val_y = getattr(values, "y", None)
        if val_t is None or val_y is None:
            raise RuntimeError(
                f"IDA solver returned missing state at z={raw_t} (flag={flag}): {message}"
            )
        t_val = float(val_t)
        y_val = np.asarray(val_y, dtype=float).copy()
        if not math.isfinite(t_val) or not np.isfinite(y_val).all():
            raise RuntimeError(
                f"IDA solver returned nonfinite state at z={t_val} (flag={flag})."
            )
        return t_val, y_val

    def solve(self) -> tuple[np.ndarray, np.ndarray]:
        if dae is None:
            raise ImportError(
                "scikits-odes (optional extra 'sundials') is required to solve "
                "the packed-bed DAE."
            )
        y0, yprime0 = self.initial_state()
        max_steps = int(self.case.solver_parameters["max_steps"])
        if max_steps < 1:
            raise ValueError(f"max_steps must be positive; got {max_steps}.")

        solver = dae(
            "ida",
            self.residual,
            first_step_size=self.case.solver_parameters["first_step_size"],
            atol=self.case.solver_parameters["atol"],
            rtol=self.case.solver_parameters["rtol"],
            algebraic_vars_idx=list(range(self.offset_Z, self.offset_Z + self.n_surf)),
            max_steps=max_steps,
            tstop=self.length,
            one_step_compute=True,
            old_api=False,
        )

        distance: list[float] = []
        solution: list[np.ndarray] = []
        state = solver.init_step(0.0, y0, yprime0)
        t_curr, y_curr = self._extract_valid_state(state)

        steps_taken = 0
        while t_curr < self.length:
            if steps_taken >= max_steps:
                raise RuntimeError(
                    f"IDA solver exceeded max_steps={max_steps} before reaching "
                    f"z={self.length} (stopped at z={t_curr})."
                )
            distance.append(t_curr)
            solution.append(y_curr)
            prev_t = t_curr
            state = solver.step(self.length)
            t_curr, y_curr = self._extract_valid_state(state)
            steps_taken += 1
            if t_curr <= prev_t:
                raise RuntimeError(
                    f"IDA solver did not advance past z={prev_t} (got z={t_curr})."
                )

        if t_curr > self.length:
            if not distance:
                raise RuntimeError(
                    f"IDA initial coordinate z={t_curr} exceeds length={self.length}."
                )
            t_prev = distance[-1]
            y_prev = solution[-1]
            alpha = (self.length - t_prev) / (t_curr - t_prev)
            y_curr = y_prev + alpha * (y_curr - y_prev)
            t_curr = float(self.length)

        distance.append(t_curr)
        solution.append(y_curr)

        return np.array(distance), np.array(solution)


class PackedBed1DSim(CaseSimulator):
    name = "packed_bed_1d"

    def __init__(
        self,
        parameter_space: Mapping[str, ParameterSpec] | None = None,
        mechanism_file_name: str = DEFAULT_MECHANISM_FILE_NAME,
        surface_phase_name: str = DEFAULT_SURFACE_PHASE_NAME,
    ):
        if parameter_space is None:
            self._parameter_space = {}
        else:
            self._parameter_space = dict(parameter_space)

        self.mechanism_file_name = mechanism_file_name
        self.surface_phase_name = surface_phase_name

    @property
    def parameter_space(self) -> Mapping[str, ParameterSpec]:
        return self._parameter_space

    def make_case(
        self,
        params: Mapping[str, Any],
    ) -> CaseParameters:
        return CaseParameters(
            initial_conditions={
                "gas/T": params["T0"],
                "gas/P": params["P0"],
                "gas/X": _inlet_composition(
                    params["inlet_nh3_mole_fraction"],
                    params["diluent_species"],
                ),
            },
            geometry={
                "length": params["length"],
                "radius": params["radius"],
                "porosity": params["porosity"],
                "tortuosity": params["tortuosity"],
                "particle_diameter": params["particle_diameter"],
                "specific_surface_area": params["specific_surface_area"],
            },
            controls={
                "inlet_velocity": params["inlet_velocity"],
                "wall_temperature": params["wall_temperature"],
                "heat_transfer_coefficient": params["heat_transfer_coefficient"],
                "solve_energy": params["solve_energy"],
                "membrane_present": params["membrane_present"],
                "membrane_permeability": params["membrane_permeability"],
                "membrane_thickness": params["membrane_thickness"],
                "membrane_species": params["membrane_species"],
                "sweep_pressure": params["sweep_pressure"],
            },
            solver_parameters={
                "first_step_size": params["first_step_size"],
                "atol": params["atol"],
                "rtol": params["rtol"],
                "max_steps": params["max_steps"],
            },
            mechanism_parameters={
                "inlet_nh3_mole_fraction": params["inlet_nh3_mole_fraction"],
                "diluent_species": params["diluent_species"],
            },
        )

    def run_case(
        self,
        case: CaseParameters,
    ) -> SimulationRecord:
        case_tic = time.perf_counter()
        model = _PackedBedModel(
            case,
            mechanism_file_name=self.mechanism_file_name,
            surface_phase_name=self.surface_phase_name,
        )

        solver_tic = time.perf_counter()
        z, solution = model.solve()
        solver_toc = time.perf_counter()

        rhou = solution[:, model.offset_rhou]
        P = solution[:, model.offset_p]
        T = solution[:, model.offset_T]
        Y = solution[:, model.offset_Y : model.offset_Y + model.n_gas]
        Z = solution[:, model.offset_Z : model.offset_Z + model.n_surf]

        X = np.zeros_like(Y)
        velocity = np.zeros_like(z)
        for i in range(len(z)):
            model.gas.TPY = T[i], P[i], Y[i]
            X[i] = model.gas.X
            velocity[i] = rhou[i] / model.gas.density

        return SimulationRecord(
            coordinates={"z": z},
            fields={
                "rhou": rhou,
                "P": P,
                "T": T,
                "Y": Y,
                "X": X,
                "Z": Z,
                "velocity": velocity,
            },
            constants=(
                case.geometry
                | case.controls
                | case.mechanism_parameters
            ),
            metadata={
                "wall_time": solver_toc - solver_tic,
                "case_wall_time": time.perf_counter() - case_tic,
                "solver_wall_time": solver_toc - solver_tic,
                "wall_time_scope": "solver_integration",
                "case_wall_time_scope": "end_to_end_case",
                "solver_wall_time_scope": "solver_integration",
                "mechanism": self.mechanism_file_name,
                "surface_phase": self.surface_phase_name,
                "gas_species": model.gas.species_names,
                "surface_species": model.surf.species_names,
                "units": {
                    "z": "m",
                    "rhou": "kg/(m^2 s)",
                    "P": "Pa",
                    "T": "K",
                    "Y": "-",
                    "X": "-",
                    "Z": "-",
                    "velocity": "m/s",
                },
                "solver_parameters": deepcopy(case.solver_parameters),
            },
        )