from __future__ import annotations

import numpy as np
import pytest

from bms_mpc_dashboard.engine import ControlLoop
from bms_mpc_dashboard.parameters import ParameterValues
from bms_mpc_dashboard.plant import PackPlant
from bms_mpc_dashboard.sources import SimulatedSource


@pytest.fixture(scope="session")
def param():
    return ParameterValues.lgm50_pack()


@pytest.fixture
def make_loop(param):
    def make(power, soc, soc_error=0.0, ambient=303.15, limits=None):
        plant = PackPlant(param, soc, ambient, seed=1)
        source = SimulatedSource(plant, lambda t: np.full_like(t, power))
        guess = np.full(plant.n_series, soc + soc_error)
        return ControlLoop(param, source, guess, ambient, limits=limits)

    return make
