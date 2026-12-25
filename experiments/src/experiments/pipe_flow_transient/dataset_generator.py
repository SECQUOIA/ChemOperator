"""Analytical dataset generation for startup flow in a circular pipe."""

from __future__ import annotations

import time
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np
from physicsnemo.sym.eq.pde import PDE
from scipy.special import j0, j1, jn_zeros  # pylint: disable=no-name-in-module
from sympy import Function, Number, Symbol

from chem_operator.datasets import (
    CaseParameters,
    CaseSimulator,
    SimulationRecord,
)
from chem_operator.sampling import ParameterSpec

LAMINAR_REYNOLDS_LIMIT = 2300.0
DEFAULT_BESSEL_SERIES_TERMS = 32
STARTUP_REFERENCES = (
    "https://en.wikipedia.org/wiki/"
    "Hagen%E2%80%93Poiseuille_equation#Startup_of_Poiseuille_flow_in_a_pipe",
    "https://archive.org/details/"
    "cftri.7494transportphenome0000rbyr/page/128/mode/2up",
)


class TransientHagenPoiseuille(PDE):
    """Nondimensional startup-flow equation for PhysicsInformer.

    With ``x = r / R``, ``t = nu * time / R**2``, and velocity normalized by
    its steady centerline value, the equation is

    ``x * velocity__t - x * velocity__x__x - velocity__x - 4 * x = 0``.

    Multiplication by ``x`` removes the cylindrical ``1 / x`` singularity.
    PhysicsInformer computes the spatial derivatives; callers provide
    ``velocity__t`` explicitly.
    """

    def __init__(self) -> None:
        self.dim = 1
        x = Symbol("x")
        t = Symbol("t")
        velocity = Function("velocity")(x, t)  # pylint: disable=not-callable
        self.equations = {
            "momentum": (
                x * velocity.diff(t)
                - x * velocity.diff(x, 2)
                - velocity.diff(x)
                - Number(4.0) * x
            )
        }


def startup_hagen_poiseuille_dimensionless_velocity(
    fourier_number: np.ndarray,
    radius_fraction: np.ndarray,
    n_terms: int = DEFAULT_BESSEL_SERIES_TERMS,
) -> np.ndarray:
    """Evaluate the exact Fourier--Bessel startup velocity solution.

    The returned velocity is normalized by the steady centerline velocity.
    ``fourier_number`` is ``nu * time / R**2`` and ``radius_fraction`` is
    ``r / R``. The infinite analytical series is truncated to ``n_terms`` for
    numerical evaluation.
    """
    fourier_number = np.asarray(fourier_number, dtype=np.float64)
    radius_fraction = np.asarray(radius_fraction, dtype=np.float64)

    if fourier_number.ndim != 1 or radius_fraction.ndim != 1:
        raise ValueError(
            "fourier_number and radius_fraction must be one-dimensional."
        )
    if not np.all(np.isfinite(fourier_number)) or np.any(fourier_number < 0.0):
        raise ValueError("fourier_number must contain finite, nonnegative values.")
    if (
        not np.all(np.isfinite(radius_fraction))
        or np.any(radius_fraction < 0.0)
        or np.any(radius_fraction > 1.0)
    ):
        raise ValueError("radius_fraction must lie between zero and one.")
    if int(n_terms) != n_terms or n_terms < 1:
        raise ValueError("n_terms must be a positive integer.")

    roots = jn_zeros(0, int(n_terms))
    radial_basis = j0(roots[:, None] * radius_fraction[None, :])
    weights = 1.0 / (roots**3 * j1(roots))
    decay = np.exp(-fourier_number[:, None] * roots[None, :] ** 2)
    velocity = (
        (1.0 - radius_fraction**2)[None, :]
        - 8.0 * np.einsum("tn,n,nr->tr", decay, weights, radial_basis)
    )

    # These conditions are exact but converge only in the infinite-series
    # limit. Set them explicitly to avoid finite-series roundoff at the edges.
    velocity[np.isclose(fourier_number, 0.0, rtol=0.0, atol=0.0), :] = 0.0
    velocity[
        :,
        np.isclose(radius_fraction, 1.0, rtol=0.0, atol=1.0e-14),
    ] = 0.0
    return velocity


def _steady_diagnostics(
    *,
    radius: float,
    length: float,
    dynamic_viscosity: float,
    density: float,
    pressure_drop: float,
) -> dict[str, float]:
    mean_velocity = (
        pressure_drop * radius**2 / (8.0 * dynamic_viscosity * length)
    )
    return {
        "steady_mean_velocity": float(mean_velocity),
        "steady_max_velocity": float(2.0 * mean_velocity),
        "steady_reynolds_number": float(
            density * mean_velocity * (2.0 * radius) / dynamic_viscosity
        ),
    }


class TransientHagenPoiseuillePipeFlowSim(CaseSimulator):
    """Generate exact analytical startup-flow trajectories."""

    name = "pipe_flow_transient"

    def __init__(
        self,
        parameter_space: Mapping[str, ParameterSpec] | None = None,
    ) -> None:
        self._parameter_space = (
            {} if parameter_space is None else dict(parameter_space)
        )
        self._profile_cache: dict[tuple[int, int, float, int], np.ndarray] = {}

    @property
    def parameter_space(self) -> Mapping[str, ParameterSpec]:
        return self._parameter_space

    @staticmethod
    def _positive(params: Mapping[str, Any], name: str) -> float:
        value = float(params[name])
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be a positive finite value.")
        return value

    @staticmethod
    def _positive_integer(params: Mapping[str, Any], name: str) -> int:
        raw_value = params[name]
        value = int(raw_value)
        if value != raw_value or value < 2:
            raise ValueError(f"{name} must be an integer of at least 2.")
        return value

    @staticmethod
    def _series_terms(params: Mapping[str, Any]) -> int:
        raw_value = params.get("series_terms", DEFAULT_BESSEL_SERIES_TERMS)
        value = int(raw_value)
        if value != raw_value or value < 1:
            raise ValueError("series_terms must be a positive integer.")
        return value

    def make_case(self, params: Mapping[str, Any]) -> CaseParameters:
        return CaseParameters(
            initial_conditions={"velocity": 0.0},
            boundary_conditions={
                "centerline/velocity_gradient": 0.0,
                "wall/velocity": 0.0,
            },
            geometry={
                "radius": self._positive(params, "radius"),
                "length": self._positive(params, "length"),
            },
            controls={
                "pressure_drop": self._positive(params, "pressure_drop"),
            },
            physical_parameters={
                "dynamic_viscosity": self._positive(
                    params, "dynamic_viscosity"
                ),
                "density": self._positive(params, "density"),
            },
            solver_parameters={
                "n_time_points": self._positive_integer(
                    params, "n_time_points"
                ),
                "n_radial_points": self._positive_integer(
                    params, "n_radial_points"
                ),
                "max_fourier_number": self._positive(
                    params, "max_fourier_number"
                ),
                "series_terms": self._series_terms(params),
            },
        )

    def dimensionless_velocity(
        self,
        *,
        n_time_points: int,
        n_radial_points: int,
        max_fourier_number: float,
        series_terms: int,
    ) -> np.ndarray:
        """Return the analytical solution on a regular dimensionless grid."""
        key = (
            n_time_points,
            n_radial_points,
            float(max_fourier_number),
            series_terms,
        )
        cached = self._profile_cache.get(key)
        if cached is not None:
            return cached.copy()

        radius_fraction = np.linspace(0.0, 1.0, n_radial_points)
        fourier_number = np.linspace(
            0.0,
            max_fourier_number,
            n_time_points,
        )
        velocity = startup_hagen_poiseuille_dimensionless_velocity(
            fourier_number,
            radius_fraction,
            n_terms=series_terms,
        )
        self._profile_cache[key] = velocity
        return velocity.copy()

    def run_case(  # pylint: disable=too-many-locals
        self, case: CaseParameters
    ) -> SimulationRecord:
        case_tic = time.perf_counter()
        radius = float(case.geometry["radius"])
        length = float(case.geometry["length"])
        pressure_drop = float(case.controls["pressure_drop"])
        dynamic_viscosity = float(
            case.physical_parameters["dynamic_viscosity"]
        )
        density = float(case.physical_parameters["density"])
        n_time_points = int(case.solver_parameters["n_time_points"])
        n_radial_points = int(case.solver_parameters["n_radial_points"])
        max_fourier_number = float(
            case.solver_parameters["max_fourier_number"]
        )
        series_terms = int(case.solver_parameters["series_terms"])

        diagnostics = _steady_diagnostics(
            radius=radius,
            length=length,
            dynamic_viscosity=dynamic_viscosity,
            density=density,
            pressure_drop=pressure_drop,
        )
        if diagnostics["steady_reynolds_number"] >= LAMINAR_REYNOLDS_LIMIT:
            raise ValueError(
                "Hagen-Poiseuille flow must remain laminar: "
                f"Re={diagnostics['steady_reynolds_number']:.6g} is not below "
                f"{LAMINAR_REYNOLDS_LIMIT:.0f}."
            )

        kinematic_viscosity = dynamic_viscosity / density
        viscous_time_scale = radius**2 / kinematic_viscosity
        pressure_gradient = -pressure_drop / length

        solver_tic = time.perf_counter()
        normalized_velocity = self.dimensionless_velocity(
            n_time_points=n_time_points,
            n_radial_points=n_radial_points,
            max_fourier_number=max_fourier_number,
            series_terms=series_terms,
        )
        fourier_number = np.linspace(
            0.0,
            max_fourier_number,
            n_time_points,
        )
        radial_coordinate = np.linspace(0.0, radius, n_radial_points)
        times = fourier_number * viscous_time_scale
        velocity = normalized_velocity * diagnostics["steady_max_velocity"]
        solver_toc = time.perf_counter()

        return SimulationRecord(
            coordinates={
                "t": times,
                "r": radial_coordinate,
            },
            fields={
                "velocity": velocity,
            },
            constants=(
                case.geometry
                | case.controls
                | case.physical_parameters
                | {
                    "pressure_gradient": pressure_gradient,
                    "kinematic_viscosity": kinematic_viscosity,
                    "viscous_time_scale": viscous_time_scale,
                }
            ),
            metadata={
                "wall_time": solver_toc - solver_tic,
                "case_wall_time": time.perf_counter() - case_tic,
                "solver_wall_time": solver_toc - solver_tic,
                "equation": "transient Hagen-Poiseuille startup flow",
                "solver": "analytical Fourier-Bessel series",
                "reference": STARTUP_REFERENCES,
                **diagnostics,
                "physicsnemo_pde": TransientHagenPoiseuille.__name__,
                "solver_parameters": deepcopy(case.solver_parameters),
                "units": {
                    "t": "s",
                    "r": "m",
                    "velocity": "m/s",
                    "radius": "m",
                    "length": "m",
                    "dynamic_viscosity": "Pa s",
                    "kinematic_viscosity": "m^2/s",
                    "density": "kg/m^3",
                    "pressure_drop": "Pa",
                    "pressure_gradient": "Pa/m",
                    "viscous_time_scale": "s",
                },
            },
        )
