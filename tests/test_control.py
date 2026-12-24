from __future__ import annotations

import numpy as np
import pytest

from bms_mpc_dashboard.controller import MPCSettings, PowerTrackingMPC
from bms_mpc_dashboard.exceptions import ParameterError
from bms_mpc_dashboard.limits import CurrentLimitCalculator, OperatingLimits


def test_ekf_corrects_wrong_initial_soc(make_loop):
    loop = make_loop(power=2500, soc=0.6, soc_error=-0.1)
    for _ in range(60):
        record = loop.step()
    assert np.abs(record["SOC estimates"] - record["True SOC"]).max() < 0.015


def test_ekf_finds_weak_cell(make_loop):
    loop = make_loop(power=3000, soc=0.7)
    loop.source.plant.fault_resistance_scale[4] = 1.8
    for _ in range(60):
        record = loop.step()
    scales = record["Resistance scales"]
    assert np.argmax(scales) == 4
    assert scales[4] == pytest.approx(1.8, abs=0.15)


def test_request_is_followed_away_from_limits(make_loop):
    loop = make_loop(power=2000, soc=0.6)
    for _ in range(10):
        record = loop.step()
    assert record["Solver success"]
    assert record["Active limits"] == []
    assert record["Power [W]"] == pytest.approx(2000, rel=0.02)


def test_charge_respects_voltage_limit(make_loop, param):
    loop = make_loop(power=-6000, soc=0.8)
    highest, active = [], set()
    for _ in range(60):
        record = loop.step()
        active.update(record["Active limits"])
        highest.append(loop.source.plant.true_voltages(record["MPC current [A]"]).max())
    assert max(highest) < param["Upper voltage cut-off [V]"]
    assert "voltage" in active


def test_temperature_limit_reduces_power(make_loop):
    limits = OperatingLimits(temperature_max=305.15)
    loop = make_loop(power=5000, soc=0.8, limits=limits)
    for _ in range(60):
        record = loop.step()
    assert "temperature" in record["Active limits"]
    assert loop.source.plant.states[3].max() < 305.15 + 0.3


def test_protection_trip_opens_contactor(make_loop):
    loop = make_loop(power=2000, soc=0.6)
    loop.step()
    loop.source.plant.states[3, 2] = 330.0
    loop.step()
    record = loop.step()
    assert record["Trip reason"] == "Cell 3 over-temperature"
    assert loop.source.plant.true_voltages(0).min() > 3
    assert abs(record["Current [A]"]) < 0.5


def test_solver_failure_falls_back_to_peak_limits(make_loop, monkeypatch):
    loop = make_loop(power=20000, soc=0.6)
    solve = loop.controller.solve

    def fail(*args):
        solution = solve(*args)
        solution.success = False
        return solution

    monkeypatch.setattr(loop.controller, "solve", fail)
    record = loop.step()
    limit = record["Discharge current limit [A]"]
    assert record["Current [A]"] == pytest.approx(limit, abs=0.5)


def test_ipopt_and_sqp_agree(param):
    low, high = np.array([0.49, 0, 0, 303.0]), np.array([0.51, 0, 0, 303.0])
    results = [
        PowerTrackingMPC(param, MPCSettings(solver=solver)).solve(
            (low, high),
            (1.0, 1.0),
            303.0,
            np.full(30, 4000.0),
            0.0,
            OperatingLimits(),
        )
        for solver in ("ipopt", "sqpmethod")
    ]
    assert all(result.success for result in results)
    np.testing.assert_allclose(results[0].current, results[1].current, atol=0.1)


def test_current_limits(param):
    calculator = CurrentLimitCalculator(param)
    states = np.zeros((4, 14))
    states[0], states[3] = 0.5, 303.15
    limits = OperatingLimits()
    peak = calculator.calculate(states, np.ones(14), 303.15, limits)
    assert peak.charge == pytest.approx(20 * 3.395)
    assert peak.discharge == pytest.approx(20 * 7.275)
    states[0, 3], states[0, 7] = limits.soc_max, limits.soc_min
    peak = calculator.calculate(states, np.ones(14), 303.15, limits)
    assert peak.charge == 0
    assert peak.discharge == 0
    assert (peak.highest_cell, peak.lowest_cell) == (3, 7)


def test_unknown_solver_is_rejected(param):
    with pytest.raises(ParameterError, match="Unknown solver"):
        PowerTrackingMPC(param, MPCSettings(solver="magic"))
