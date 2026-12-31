from __future__ import annotations

import numpy as np
import pytest

from bms_mpc_dashboard.exceptions import ParameterError
from bms_mpc_dashboard.model import TheveninModel
from bms_mpc_dashboard.parameters import ParameterValues

P = [300.0, 1.0, 1.0, 1.0]


def test_voltage_at_rest_is_open_circuit_voltage(param):
    table = param["OCV table"]
    output = TheveninModel(param).output_function()
    for soc, ocv in table.to_numpy()[::6]:
        assert float(output([soc, 0, 0, 300], 0, P)) == pytest.approx(ocv, abs=1e-6)


@pytest.mark.parametrize("cell", ["lgm50_pack", "lfp_pack"])
def test_ocv_increases_with_soc(cell):
    output = TheveninModel(getattr(ParameterValues, cell)()).output_function()
    soc = np.linspace(0, 1, 201)
    x = np.vstack([soc, 0 * soc, 0 * soc, 300 + 0 * soc])
    assert np.all(np.diff(output(x, 0, P).full()[0]) > 0)


def test_discharge_lowers_soc_and_voltage(param):
    model = TheveninModel(param)
    x_next = model.step_function(10)([0.5, 0, 0, 300], 5.0, P).full().ravel()
    assert x_next[0] == pytest.approx(0.5 - 5 * 10 / 3600 / 5.1532)
    assert x_next[3] > 300
    output = model.output_function()
    assert output(x_next, 5.0, P) < output([0.5, 0, 0, 300], 0, P)


@pytest.mark.parametrize("current", [-3.4, 7.3])
@pytest.mark.parametrize("soc", [0.1, 0.5, 0.9])
def test_fast_step_matches_fine_runge_kutta(param, soc, current):
    model = TheveninModel(param)
    x = [soc, 0.02, 0.01, 305]
    fast = model.fast_step_function(10)(x, current, P).full().ravel()
    fine = model.step_function(10, 20)(x, current, P).full().ravel()
    assert np.all(np.abs(fast - fine) < [1e-12, 1e-3, 1e-3, 3e-3])


def test_unknown_parameter_is_rejected(param):
    with pytest.raises(ParameterError, match="Unknown"):
        param.copy().update({"Cell capacity": 5})
    with pytest.raises(ParameterError, match="not found"):
        param["Cell capacity"]
