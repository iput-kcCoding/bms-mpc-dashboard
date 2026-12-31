"""Simulated battery pack that stands in for the real hardware."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bms_mpc_dashboard.model import TheveninModel
from bms_mpc_dashboard.parameters import ParameterValues


@dataclass
class Measurement:
    """
    One set of BMS sensor readings.

    Parameters
    ----------
    time : float
        Time [s].
    current : float
        Pack current [A], positive on discharge.
    cell_voltages : numpy.ndarray
        Voltage of each series cell group [V].
    cell_temperatures : numpy.ndarray
        Temperature of each series cell group [K].
    balancing : numpy.ndarray of bool, optional
        Cell groups that the hardware is balancing, if it reports them.
    """

    time: float
    current: float
    cell_voltages: np.ndarray
    cell_temperatures: np.ndarray
    balancing: np.ndarray | None = None


class PackPlant:
    """
    Series string of parallel cell groups with cell-to-cell spread and sensor noise.

    Cells inside a parallel group are assumed to share the current equally.

    Parameters
    ----------
    parameter_values : ParameterValues
        Cell, pack and sensor parameters.
    initial_soc : float
        Mean initial state of charge.
    ambient_temperature : float
        Ambient temperature [K], also the initial cell temperature.
    dt : float
        Simulation step [s].
    seed : int, optional
        Seed for the spread and the noise.
    """

    def __init__(
        self,
        parameter_values: ParameterValues,
        initial_soc: float,
        ambient_temperature: float,
        dt: float = 1.0,
        seed: int = 0,
    ):
        param = self.parameter_values = parameter_values
        self.dt = dt
        self.time = 0.0
        self.ambient_temperature = ambient_temperature
        self.n_series = param["Number of cells in series"]
        self.n_parallel = param["Number of cells in parallel"]
        self._rng = np.random.default_rng(seed)

        model = TheveninModel(param)
        self._step = model.step_function(dt).map(self.n_series)
        self._output = model.output_function().map(self.n_series)

        def spread(name):
            return param[name] * self._rng.standard_normal(self.n_series)

        soc = initial_soc + spread("Initial SOC spread (standard deviation)")
        self.states = np.zeros((model.n_states, self.n_series))
        self.states[0] = np.clip(soc, 0.0, 1.0)
        self.states[3] = ambient_temperature
        self.capacity_scale = 1 + spread(
            "Capacity spread (relative standard deviation)"
        )
        self.resistance_scale = 1 + spread(
            "Resistance spread (relative standard deviation)"
        )
        # Changed at run time to inject faults.
        self.fault_resistance_scale = np.ones(self.n_series)
        self.cooling_scale = 1.0

    @property
    def soc(self) -> np.ndarray:
        """True state of charge of each cell group."""
        return self.states[0].copy()

    def _parameters(self) -> np.ndarray:
        return np.vstack(
            [
                np.full(self.n_series, self.ambient_temperature),
                self.capacity_scale,
                self.resistance_scale * self.fault_resistance_scale,
                np.full(self.n_series, self.cooling_scale),
            ]
        )

    def _cell_currents(
        self, pack_current: float, balancing: np.ndarray | None
    ) -> np.ndarray:
        currents = np.full(self.n_series, pack_current)
        if balancing is not None:
            currents += balancing * self.parameter_values["Balancing current [A]"]
        return currents[None, :] / self.n_parallel

    def step(self, pack_current: float, balancing: np.ndarray | None = None) -> None:
        """
        Advance the pack by one step.

        Parameters
        ----------
        pack_current : float
            Pack current [A], positive on discharge.
        balancing : numpy.ndarray of bool, optional
            Cell groups with an active bleed resistor.
        """
        cell_currents = self._cell_currents(pack_current, balancing)
        self.states = self._step(self.states, cell_currents, self._parameters()).full()
        self.time += self.dt

    def true_voltages(
        self, pack_current: float, balancing: np.ndarray | None = None
    ) -> np.ndarray:
        """Return the noise-free cell voltages [V]."""
        cell_currents = self._cell_currents(pack_current, balancing)
        return self._output(self.states, cell_currents, self._parameters()).full()[0]

    def measure(
        self, pack_current: float, balancing: np.ndarray | None = None
    ) -> Measurement:
        """Return noisy sensor readings at the present time."""
        param, normal = self.parameter_values, self._rng.standard_normal
        return Measurement(
            time=self.time,
            current=pack_current
            + param["Current noise standard deviation [A]"] * normal(),
            cell_voltages=self.true_voltages(pack_current, balancing)
            + param["Voltage noise standard deviation [V]"] * normal(self.n_series),
            cell_temperatures=self.states[3]
            + param["Temperature noise standard deviation [K]"] * normal(self.n_series),
        )
