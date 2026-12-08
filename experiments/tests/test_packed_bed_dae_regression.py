"""Regression tests for packed-bed 1D DAE conservation, heat transfer, and IDA endpoint handling (#45)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.packed_bed_1d import dataset_generator as pb


def _sample_case(
    *,
    membrane_present: bool = True,
    solve_energy: bool = True,
    sweep_pressure: float = 1.0e5,
    inlet_X: dict[str, float] | None = None,
    wall_temperature: float = 723.0,
    length: float = 5.0e-2,
    max_steps: int = 8000,
):
    sim = pb.PackedBed1DSim()
    case = sim.make_case(
        {
            "T0": 673.15,
            "P0": 5.0e5,
            "inlet_velocity": 1.5e-3,
            "inlet_nh3_mole_fraction": 0.985,
            "wall_temperature": wall_temperature,
            "diluent_species": "AR",
            "length": length,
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
            "sweep_pressure": sweep_pressure,
            "first_step_size": 1.0e-15,
            "atol": 1.0e-14,
            "rtol": 1.0e-6,
            "max_steps": max_steps,
        }
    )
    if inlet_X is not None:
        case.initial_conditions["gas/X"] = inlet_X
    return case


@pytest.mark.parametrize(
    ("mode", "membrane_present", "inlet_X", "sweep_pressure", "expected_sign"),
    [
        ("disabled", False, {"NH3": 0.985, "AR": 0.015}, 1.0e5, 0.0),
        ("inflow", True, {"NH3": 0.985, "AR": 0.015}, 1.0e5, 1.0),
        ("outflow", True, {"NH3": 0.4, "H2": 0.5, "AR": 0.1}, 1.0e4, -1.0),
    ],
)
def test_species_elemental_and_enthalpy_conservation_from_first_principles(
    mode: str,
    membrane_present: bool,
    inlet_X: dict[str, float],
    sweep_pressure: float,
    expected_sign: float,
):
    """Verify signed membrane source, mass-fraction sum, elemental flux, and full enthalpy closure."""
    case = _sample_case(
        membrane_present=membrane_present,
        solve_energy=True,
        sweep_pressure=sweep_pressure,
        inlet_X=inlet_X,
    )
    model = pb._PackedBedModel(
        case,
        pb.DEFAULT_MECHANISM_FILE_NAME,
        pb.DEFAULT_SURFACE_PHASE_NAME,
    )
    # initial_state() advances surface coverages to steady state (sdot_s ~ 0)
    # and returns yprime0 = -res(0, y0, 0) = exact implied spatial derivatives.
    y0, yprime0 = model.initial_state()

    # Check residual evaluates to zero at (y0, yprime0) for differential variables.
    res_check = np.zeros_like(y0)
    model.residual(0.0, y0, yprime0, res_check)
    assert np.allclose(res_check[: model.offset_Z], 0.0, atol=1.0e-12)

    rhou = y0[model.offset_rhou]
    p = y0[model.offset_p]
    T = y0[model.offset_T]
    Y = y0[model.offset_Y : model.offset_Y + model.n_gas]
    drhoudz = yprime0[model.offset_rhou]
    dTdz = yprime0[model.offset_T]
    dYdz = yprime0[model.offset_Y : model.offset_Y + model.n_gas]

    # 1. Mass-fraction sum conservation: sum_k dY_k/dz == 0 identically.
    assert np.isclose(np.sum(dYdz), 0.0, atol=1.0e-12)

    # 2. Independently compute signed volumetric membrane mass source from first principles.
    model.gas.TPY = T, p, Y
    area2vol = 2.0 / case.geometry["radius"]
    permeance = (
        case.controls["membrane_permeability"] / case.controls["membrane_thickness"]
    )
    W_g = model.gas.molecular_weights
    h2_idx = model.gas.species_index("H2")
    if membrane_present:
        p_h2 = p * model.gas.X[h2_idx]
        expected_mem_source = -area2vol * permeance * (p_h2 - sweep_pressure) * W_g[h2_idx]
        assert np.sign(expected_mem_source) == expected_sign
    else:
        expected_mem_source = 0.0

    # 3. Elemental molar flux conservation for every element (N, H, Ar):
    #    sum_k (n_{e,k} / W_k) * d(rhou * Y_k)/dz == (n_{e,H2} / W_H2) * expected_mem_source
    #    at surface steady state (sum_k n_{e,k} * sdot_g_k == 0).
    d_rhou_Y_dz = rhou * dYdz + Y * drhoudz
    assert np.isclose(np.sum(d_rhou_Y_dz), drhoudz, rtol=1.0e-12, atol=1.0e-12)
    for elem in ("N", "H", "Ar"):
        if elem not in model.gas.element_names:
            continue
        atoms = np.array(
            [model.gas.n_atoms(k, elem) for k in range(model.n_gas)], dtype=float
        )
        lhs_elem_flux_deriv = float(np.sum((atoms / W_g) * d_rhou_Y_dz))
        rhs_elem_source = float((atoms[h2_idx] / W_g[h2_idx]) * expected_mem_source)
        # Surface steady state holds to ~1e-8 relative tolerance from Cantera advance_coverages_to_steady_state.
        scale = max(abs(rhs_elem_source), float(np.sum(np.abs((atoms / W_g) * d_rhou_Y_dz))), 1.0)
        assert np.isclose(lhs_elem_flux_deriv, rhs_elem_source, rtol=1.0e-6, atol=1.0e-7 * scale), (
            f"[{mode}] Elemental {elem} conservation mismatch: lhs={lhs_elem_flux_deriv:.6e}, "
            f"rhs={rhs_elem_source:.6e}"
        )

    # 4. Full enthalpy balance closure (without canceling chem_term):
    #    rhou * cp * dT/dz + sum_k (h_k / W_k) * d(rhou * Y_k)/dz
    #      == (4 / D_h) * h_conv * (T_wall - T) + expected_mem_source * (h_H2 / W_H2)
    cp = model.gas.cp_mass
    hk_mass = model.gas.partial_molar_enthalpies / W_g  # J / kg
    lhs_enthalpy_deriv = rhou * cp * dTdz + float(np.sum(hk_mass * d_rhou_Y_dz))
    q_wall = (4.0 / (2.0 * case.geometry["radius"])) * case.controls["heat_transfer_coefficient"] * (
        case.controls["wall_temperature"] - T
    )
    rhs_enthalpy_source = q_wall + expected_mem_source * hk_mass[h2_idx]
    assert np.isclose(lhs_enthalpy_deriv, rhs_enthalpy_source, rtol=1.0e-12, atol=1.0e-8), (
        f"[{mode}] Enthalpy balance mismatch: lhs={lhs_enthalpy_deriv:.6e}, rhs={rhs_enthalpy_source:.6e}"
    )


def test_disabled_membrane_ignores_nan_sweep_pressure_and_validates_length():
    """membrane_present=False must not propagate NaN from unused sweep_pressure; length <= 0 raises."""
    case = _sample_case(membrane_present=False, sweep_pressure=float("nan"))
    model = pb._PackedBedModel(
        case, pb.DEFAULT_MECHANISM_FILE_NAME, pb.DEFAULT_SURFACE_PHASE_NAME
    )
    y0, yprime0 = model.initial_state()
    assert np.isfinite(yprime0).all()

    bad_case = _sample_case(length=0.0)
    with pytest.raises(ValueError, match="length must be finite and positive"):
        pb._PackedBedModel(
            bad_case, pb.DEFAULT_MECHANISM_FILE_NAME, pb.DEFAULT_SURFACE_PHASE_NAME
        )


def test_solve_tstop_clipping_max_steps_and_nonfinite_guards(monkeypatch):
    """solve() must pass tstop=length, clip overshoot, enforce max_steps, and reject errors/NaNs."""
    case = _sample_case(membrane_present=False, solve_energy=True, max_steps=5)
    model = pb._PackedBedModel(
        case, pb.DEFAULT_MECHANISM_FILE_NAME, pb.DEFAULT_SURFACE_PHASE_NAME
    )

    class FakeValues:
        def __init__(self, t, y):
            self.t = t
            self.y = y

    class FakeState:
        def __init__(self, t, y, flag=0, message="IDA_SUCCESS", errors=None):
            self.values = FakeValues(t, y)
            self.flag = flag
            self.message = message
            self.errors = errors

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
    assert np.isclose(z[-1], model.length, rtol=0.0, atol=1.0e-12)
    assert sol.shape == (len(z), model.n_var)

    # Defensive linear interpolation if a solver overshoots self.length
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
    assert np.isclose(z_over[-1], model.length, rtol=0.0, atol=1.0e-12)
    expected_T_end = sol_over[1, model.offset_T] + (0.05 - 0.03) / (0.055 - 0.03) * 25.0
    assert np.isclose(sol_over[-1, model.offset_T], expected_T_end, rtol=1.0e-12)

    # Warning flag (99) emits RuntimeWarning without aborting
    class WarningSolver(TStopSolver):
        def step(self, t_end):
            return FakeState(t_end, self._y0.copy(), flag=99, message="IDA_WARNING")

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: WarningSolver(*a, **kw))
    with pytest.warns(RuntimeWarning, match="IDA solver warning"):
        z_warn, _ = model.solve()
    assert np.isclose(z_warn[-1], model.length, rtol=0.0, atol=1.0e-12)

    # Missing state on nonnegative flag raises RuntimeError
    class MissingStateSolver(TStopSolver):
        def step(self, t_end):
            return FakeState(None, None, flag=0, message="MISSING")

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: MissingStateSolver(*a, **kw))
    with pytest.raises(RuntimeError, match="missing state"):
        model.solve()

    # Non-positive max_steps raises ValueError
    bad_steps_case = _sample_case(membrane_present=False, max_steps=0)
    bad_steps_model = pb._PackedBedModel(
        bad_steps_case, pb.DEFAULT_MECHANISM_FILE_NAME, pb.DEFAULT_SURFACE_PHASE_NAME
    )
    with pytest.raises(ValueError, match="max_steps must be positive"):
        bad_steps_model.solve()

    # Negative flag with values.t=None and errors.t set (real scikits.odes convention)
    class FailingSolver(TStopSolver):
        def step(self, t_end):
            return FakeState(
                None,
                None,
                flag=-1,
                message="IDA_TOO_MUCH_WORK",
                errors=FakeValues(0.0123, None),
            )

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: FailingSolver(*a, **kw))
    with pytest.raises(RuntimeError, match="z=0.0123"):
        model.solve()

    # Nonfinite coordinate NaN must raise instead of returning a trajectory ending in NaN
    class NaNTimeSolver(TStopSolver):
        def step(self, t_end):
            return FakeState(float("nan"), self._y0.copy(), flag=0)

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: NaNTimeSolver(*a, **kw))
    with pytest.raises(RuntimeError, match="nonfinite"):
        model.solve()

    # Nonfinite state component must raise
    class NaNStateSolver(TStopSolver):
        def step(self, t_end):
            bad_y = self._y0.copy()
            bad_y[model.offset_T] = float("nan")
            return FakeState(0.02, bad_y, flag=0)

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: NaNStateSolver(*a, **kw))
    with pytest.raises(RuntimeError, match="nonfinite"):
        model.solve()

    # Stalled step must raise
    class StalledSolver(TStopSolver):
        def step(self, t_end):
            return FakeState(0.0, self._y0.copy(), flag=0)

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: StalledSolver(*a, **kw))
    with pytest.raises(RuntimeError, match="did not advance"):
        model.solve()

    # Exceeding max_steps across Python one-step loop must raise
    class SlowStepSolver(TStopSolver):
        def step(self, t_end):
            self._step_idx += 1
            return FakeState(0.001 * self._step_idx, self._y0.copy(), flag=0)

    monkeypatch.setattr(pb, "dae", lambda *a, **kw: SlowStepSolver(*a, **kw))
    with pytest.raises(RuntimeError, match="exceeded max_steps=5"):
        model.solve()


@pytest.mark.skipif(pb.dae is None, reason="scikits-odes (sundials extra) is not installed")
@pytest.mark.parametrize("membrane_present", [False, True])
def test_real_ida_integration_reaches_exact_length(membrane_present: bool):
    """End-to-end SUNDIALS IDA check executed when the optional sundials extra is installed."""
    case = _sample_case(membrane_present=membrane_present, solve_energy=True)
    sim = pb.PackedBed1DSim()
    record = sim.run_case(case)
    z = record.coordinates["z"]
    assert np.isclose(z[0], 0.0, rtol=0.0, atol=1.0e-15)
    assert np.isclose(z[-1], case.geometry["length"], rtol=0.0, atol=1.0e-12)
    assert np.isfinite(record.fields["T"]).all()
    assert np.allclose(np.sum(record.fields["Y"], axis=-1), 1.0, atol=1.0e-5)
