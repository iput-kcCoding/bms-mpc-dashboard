"""Peak-current limits, also known as state of power."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bms_mpc_dashboard.model import TheveninModel
from bms_mpc_dashboard.parameters import ParameterValues


@dataclass
class OperatingLimits:
    """
    Limits that the controller has to respect.

    Parameters
    ----------
    soc_min, soc_max : float
        State-of-charge window.
    temperature_max : float
        Maximum cell temperature [K].
    voltage_margin : float
        Back-off from the cell voltage cut-offs [V].
    """

    soc_min: float = 0.1
    soc_max: float = 0.9
    temperature_max: float = 318.15
    voltage_margin: float = 0.01


@dataclass
class CurrentLimits:
    """
    Pack current that can be held over the limit window.

    Parameters
    ----------
    charge, discharge : float
        Magnitude of the limits [A].
    highest_cell, lowest_cell : int
        Cell groups that reach the upper and lower voltage limit first.
    """

    charge: float
    discharge: float
    highest_cell: int
    lowest_cell: int


class CurrentLimitCalculator:
    """
    Find the largest constant current that keeps every cell inside its limits.

    Parameters
    ----------
    parameter_values : ParameterValues
        Cell and pack parameters.
    window : float, optional
        Time for which the current must be sustainable [s].
    """

    def __init__(self, parameter_values: ParameterValues, window: float = 10.0):
        self.parameter_values = param = parameter_values
        self.window = window
        self.n_series = param["Number of cells in series"]
        self.n_parallel = param["Number of cells in parallel"]
        model = TheveninModel(param)
        self._step = model.fast_step_function(window).map(self.n_series)
        self._output = model.output_function().map(self.n_series)

    def _simulate(self, states, currents, parameters):
        final = self._step(states, currents[None, :], parameters).full()
        voltage = self._output(final, currents[None, :], parameters).full()[0]
        return final, voltage

    def calculate(
        self,
        states: np.ndarray,
        resistance_scale: np.ndarray,
        ambient_temperature: float,
        limits: OperatingLimits,
    ) -> CurrentLimits:
        """
        Calculate the limits by bisection, for all cells at once.

        Parameters
        ----------
        states : numpy.ndarray
            Model states, one column per cell group.
        resistance_scale : numpy.ndarray
            Resistance of each cell group relative to the table.
        ambient_temperature : float
            Ambient temperature [K].
        limits : OperatingLimits
            Operating limits.

        Returns
        -------
        CurrentLimits
            Pack limits set by the weakest cell.
        """
        param = self.parameter_values
        ones = np.ones(self.n_series)
        parameters = np.vstack(
            [ambient_temperature * ones, ones, resistance_scale, ones]
        )
        v_max = param["Upper voltage cut-off [V]"] - limits.voltage_margin
        v_min = param["Lower voltage cut-off [V]"] + limits.voltage_margin

        def solve(sign, maximum):
            def feasible(magnitude):
                final, voltage = self._simulate(states, sign * magnitude, parameters)
                if sign < 0:
                    inside = (voltage <= v_max) & (final[0] <= limits.soc_max)
                else:
                    inside = (voltage >= v_min) & (final[0] >= limits.soc_min)
                return inside & (final[3] <= limits.temperature_max), voltage

            is_feasible, voltage = feasible(maximum * ones)
            low = np.where(is_feasible, maximum, 0.0)
            high = maximum * ones
            for _ in range(14):
                middle = (low + high) / 2
                inside, _ = feasible(middle)
                low, high = (
                    np.where(inside, middle, low),
                    np.where(inside, high, middle),
                )
            return float(low.min()) * self.n_parallel, voltage

        charge, v_charge = solve(-1, param["Maximum cell charge current [A]"])
        discharge, v_discharge = solve(1, param["Maximum cell discharge current [A]"])
        return CurrentLimits(
            charge=charge,
            discharge=discharge,
            highest_cell=int(np.argmax(v_charge)),
            lowest_cell=int(np.argmin(v_discharge)),
        )
