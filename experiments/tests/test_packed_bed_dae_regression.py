"""Regression tests for packed-bed 1D DAE conservation, heat transfer, and IDA endpoint handling (#45)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.packed_bed_1d import dataset_generator as pb


def _sample_case(*, membrane_present: bool = True, solve_energy: bool = True):
    sim = pb.PackedBed1DSim()
    return sim.make_case(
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
            "solve_energy": solve_energy,
            "membrane_present": membrane_present,
            "membrane_permeability": 1.0e-15,
            "membrane_thickness": 3.0e-6,
            "membrane_species": "H2",
            "sweep_pressure": 1.0e5,
            "first_step_size": 1.0e-15,
            "atol": 1.0e-14,
            "rtol": 1.0e-6,
            "max_steps": 8000,
        }
    )


def test_species_residuals_sum_to_zero_with_active_membrane():
    """Species mass-fraction residuals must satisfy sum_k(res[Y_k]) == 0 for sum_k(Y_k) == 1."""
    case = _sample_case(membrane_present=True, solve_energy=True)
    model = pb._PackedBedModel(
        case,
        pb.DEFAULT_MECHANISM_FILE_NAME,
        pb.DEFAULT_SURFACE_PHASE_NAME,
    )
    y0, _ = model.initial_state()
    yprime = np.zeros_like(y0)
    res = np.zeros_like(y0)
    model.residual(0.0, y0, yprime, res)

    res_Y = res[model.offset_Y : model.offset_Y + model.n_gas]
    assert np.isclose(np.sum(res_Y), 0.0, atol=1.0e-12)

    # Verify individual membrane contribution scales inversely with rhou.
    case_no_mem = _sample_case(membrane_present=False, solve_energy=True)
    model_no_mem = pb._PackedBedModel(
        case_no_mem,
        pb.DEFAULT_MECHANISM_FILE_NAME,
        pb.DEFAULT_SURFACE_PHASE_NAME,
    )
    res_no_mem = np.zeros_like(y0)
    model_no_mem.residual(0.0, y0, yprime, res_no_mem)

    rhou = y0[model.offset_rhou]
    delta_rhou_res = res_no_mem[model.offset_rhou] - res[model.offset_rhou]
    assert delta_rhou_res != 0.0
    # delta_rhou_res equals mem_mass_source = area2vol * membrane_flux.
    expected_delta_res_Y = (
        y0[model.offset_Y : model.offset_Y + model.n_gas] * delta_rhou_res
    ) / rhou
    expected_delta_res_Y[model.membrane_sp_ind] -= delta_rhou_res / rhou
    observed_delta_res_Y = (
        res[model.offset_Y : model.offset_Y + model.n_gas]
        - res_no_mem[model.offset_Y : model.offset_Y + model.n_gas]
    )
    assert np.allclose(observed_delta_res_Y, expected_delta_res_Y, rtol=1.0e-12, atol=1.0e-14)


def test_energy_convective_term_has_volumetric_units_without_extra_circumference():
    """Wall heat transfer must use volumetric 4/D_h = 2/R scaling without an extra 2*pi*R factor."""
    case_heated = _sample_case(membrane_present=False, solve_energy=True)
    case_adiabatic = _sample_case(membrane_present=False, solve_energy=True)
    case_adiabatic.controls["wall_temperature"] = case_adiabatic.initial_conditions["gas/T"]

    m_heated = pb._PackedBedModel(
        case_heated, pb.DEFAULT_MECHANISM_FILE_NAME, pb.DEFAULT_SURFACE_PHASE_NAME
    )
    m_adiab = pb._PackedBedModel(
        case_adiabatic, pb.DEFAULT_MECHANISM_FILE_NAME, pb.DEFAULT_SURFACE_PHASE_NAME
    )
    y0, _ = m_heated.initial_state()
    yprime = np.zeros_like(y0)
    res_h = np.zeros_like(y0)
    res_a = np.zeros_like(y0)
    m_heated.residual(0.0, y0, yprime, res_h)
    m_adiab.residual(0.0, y0, yprime, res_a)

    delta_res_T = res_a[m_heated.offset_T] - res_h[m_heated.offset_T]
    rhou = y0[m_heated.offset_rhou]
    cp = m_heated.gas.cp_mass
    expected_conv_slope = (
        (4.0 / m_heated.D_h)
        * m_heated.h_coeff
        * (m_heated.T_wall - y0[m_heated.offset_T])
        / (rhou * cp)
    )
    assert np.isclose(delta_res_T, expected_conv_slope, rtol=1.0e-6)


def test_solve_passes_tstop_clips_overshoot_and_raises_on_ida_errors(monkeypatch):
    """solve() must configure tstop=length, interpolate any overshoot to length, and raise on failure."""
    case = _sample_case(membrane_present=False, solve_energy=True)
    model = pb._PackedBedModel(
        case, pb.DEFAULT_MECHANISM_FILE_NAME, pb.DEFAULT_SURFACE_PHASE_NAME
    )

    class FakeValues:
        def __init__(self, t, y):
            self.t = t
            self.y = y

    class FakeState:
        def __init__(self, t, y, flag=0, message="IDA_SUCCESS"):
            self.values = FakeValues(t, y)
            self.flag = flag
            self.message = message

    recorded_kwargs: dict[str, object] = {}

    class TStopSolver:
        def __init__(self, *args, **kwargs):
            recorded_kwargs.update(kwargs)
            self._step_idx = 0

        def init_step(self, t0, y0, yprime0):
            self._y0 = y0.copy()
            return FakeState(0.0, y0.copy(), flag=0)

        def step(self, t_end):
            self._step_idx += 1
            if self._step_idx == 1:
                return FakeState(0.03, self._y0.copy(), flag=0)
            return FakeState(t_end, self._y0.copy(), flag=1, message="IDA_TSTOP_RETURN")

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: TStopSolver(*a, **kw))
    z, sol = model.solve()
    assert recorded_kwargs.get("tstop") == model.length
    assert np.isclose(z[-1], model.length, atol=1.0e-12)
    assert sol.shape == (len(z), model.n_var)

    # Defensive interpolation if an external solver slightly overshoots self.length
    class OvershootingSolver(TStopSolver):
        def step(self, t_end):
            self._step_idx += 1
            if self._step_idx == 1:
                return FakeState(0.03, self._y0.copy(), flag=0)
            y_far = self._y0.copy()
            y_far[model.offset_T] += 25.0
            return FakeState(0.055, y_far, flag=0)

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: OvershootingSolver(*a, **kw))
    z_over, sol_over = model.solve()
    assert np.isclose(z_over[-1], model.length, atol=1.0e-12)
    expected_T_end = sol_over[1, model.offset_T] + (0.05 - 0.03) / (0.055 - 0.03) * 25.0
    assert np.isclose(sol_over[-1, model.offset_T], expected_T_end, rtol=1.0e-12)

    class FailingSolver(TStopSolver):
        def step(self, t_end):
            return FakeState(0.01, self._y0.copy(), flag=-1, message="IDA_TOO_MUCH_WORK")

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: FailingSolver(*a, **kw))
    with pytest.raises(RuntimeError, match="IDA solver failed"):
        model.solve()

    class StalledSolver(TStopSolver):
        def step(self, t_end):
            return FakeState(0.0, self._y0.copy(), flag=0)

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: StalledSolver(*a, **kw))
    with pytest.raises(RuntimeError, match="did not advance"):
        model.solve()
