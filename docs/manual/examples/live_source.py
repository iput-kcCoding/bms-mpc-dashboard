import numpy as np
from bms_mpc_dashboard.engine import ControlLoop
from bms_mpc_dashboard.parameters import KELVIN, ParameterValues
from bms_mpc_dashboard.plant import Measurement
from bms_mpc_dashboard.sources import DataSource, initial_soc_from_voltage


class LiveSource(DataSource):
    """Connect the control loop to a hardware driver supplied by the user."""

    label = "Live pack"
    is_controllable = False  # advisory: the pack ignores the MPC current
    dt = 1.0

    def __init__(self, driver, requested_power_W):
        self.driver = driver
        self.power = requested_power_W
        self.latest = self._measure(0.0)

    def _measure(self, time):
        current, voltages, temperatures_degC = self.driver.read()
        return Measurement(
            time=time,
            current=current,  # positive on discharge
            cell_voltages=np.asarray(voltages),
            cell_temperatures=np.asarray(temperatures_degC) + KELVIN,
        )

    def read(self):
        return self.latest

    def advance(self, current, balancing):
        self.driver.wait_for_next_sample()  # returns once every dt seconds
        self.latest = self._measure(self.latest.time + self.dt)
        return self.latest

    def requested_power(self, times):
        return np.full(len(times), self.power)


def make_loop(driver, requested_power_W):
    """Return a control loop that runs on the live measurements."""
    param = ParameterValues.lgm50_pack()
    source = LiveSource(driver, requested_power_W)
    initial_soc = initial_soc_from_voltage(param, source.read())
    return ControlLoop(param, source, initial_soc, ambient_temperature=303.15)
