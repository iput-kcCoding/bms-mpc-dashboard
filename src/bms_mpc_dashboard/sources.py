"""Data sources that feed the dashboard: a simulated pack or a recorded log."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bms_mpc_dashboard.exceptions import DataSourceError
from bms_mpc_dashboard.parameters import KELVIN, ParameterValues
from bms_mpc_dashboard.plant import Measurement, PackPlant


@dataclass
class LinkStatus:
    """
    State of the connection to live hardware.

    Parameters
    ----------
    age : float
        Time since the last complete scan [s].
    is_stale : bool
        Whether that is too long ago to trust the values on the page.
    faults : tuple of str
        Faults reported by the hardware.
    warnings : tuple of str
        Conditions that reduce the value of the estimates.
    n_scans, n_rejected, n_interpolated : int
        Complete scans, incomplete or invalid scans, and samples filled in between.
    """

    age: float
    is_stale: bool
    faults: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    n_scans: int = 0
    n_rejected: int = 0
    n_interpolated: int = 0


class DataSource(ABC):
    """
    Interface between the control loop and a pack.

    A hardware driver, for example for CAN, only has to implement these members.

    Attributes
    ----------
    label : str
        Description shown in the dashboard header.
    is_controllable : bool
        Whether the pack follows the current commanded by the MPC.
    dt : float
        Sampling time of the measurements [s].
    """

    label: str
    is_controllable: bool
    dt: float

    @abstractmethod
    def read(self) -> Measurement:
        """Return the most recent measurement."""

    @abstractmethod
    def advance(self, current: float, balancing: np.ndarray) -> Measurement:
        """
        Apply a pack current for one sampling interval and measure at its end.

        Parameters
        ----------
        current : float
            Commanded pack current [A], ignored by sources that are not controllable.
        balancing : numpy.ndarray of bool
            Cell groups with an active bleed resistor.
        """

    @abstractmethod
    def requested_power(self, times: np.ndarray) -> np.ndarray:
        """Return the requested pack power [W] at the given times [s]."""

    def wait_ready(self, n_samples: int, timeout: float) -> bool:
        """
        Wait until ``advance`` can be called ``n_samples`` times without blocking.

        Parameters
        ----------
        n_samples : int
            Number of samples needed.
        timeout : float
            Longest time to wait [s].
        """
        return True

    @property
    def link_status(self) -> LinkStatus | None:
        """State of the connection, known only for live hardware."""
        return None

    @property
    def finished(self) -> bool:
        """Whether the source has run out of data."""
        return False

    @property
    def true_soc(self) -> np.ndarray | None:
        """True state of charge, known only for a simulated pack."""
        return None


class SimulatedSource(DataSource):
    """
    Closed-loop simulation of the pack.

    Parameters
    ----------
    plant : PackPlant
        Simulated pack.
    request : callable
        Function that maps time [s] to requested power [W].
    """

    label = "Simulated data"
    is_controllable = True

    def __init__(self, plant: PackPlant, request: Callable[[np.ndarray], np.ndarray]):
        self.plant = plant
        self.dt = plant.dt
        self._request = request
        self._latest = plant.measure(0.0)

    def read(self) -> Measurement:
        return self._latest

    def advance(self, current: float, balancing: np.ndarray) -> Measurement:
        self.plant.step(current, balancing)
        self._latest = self.plant.measure(current, balancing)
        return self._latest

    def requested_power(self, times: np.ndarray) -> np.ndarray:
        return self._request(np.asarray(times, dtype=float))

    @property
    def true_soc(self) -> np.ndarray:
        return self.plant.soc


class CSVReplaySource(DataSource):
    """
    Replay of a recorded log. The MPC runs in advisory mode.

    Required columns are ``Time [s]``, ``Current [A]`` (positive on discharge),
    ``Cell 1 voltage [V]``, ``Cell 2 voltage [V]``, and so on, and either
    ``Cell 1 temperature [degC]``, and so on, or a single ``Temperature [degC]``.
    ``Requested power [W]`` is optional and defaults to the measured power.

    Parameters
    ----------
    path : str or pathlib.Path
        Path of the CSV file.
    control_interval : float
        Sample time of the controller [s].
    """

    is_controllable = False

    def __init__(self, path: str | Path, control_interval: float):
        path = Path(path)
        try:
            data = pd.read_csv(path)
        except (OSError, ValueError) as error:
            raise DataSourceError(f"Cannot read '{path}': {error}") from error
        self.label = f"Replay of {path.name}"
        voltage_names = self._cell_columns(data, "voltage [V]")
        temperature_names = self._cell_columns(data, "temperature [degC]")
        if not temperature_names and "Temperature [degC]" in data:
            temperature_names = ["Temperature [degC]"] * len(voltage_names)
        required = ["Time [s]", "Current [A]"]
        missing = [name for name in required if name not in data]
        if missing or not voltage_names:
            raise DataSourceError(
                f"'{path.name}' needs the columns {required} and 'Cell 1 voltage [V]'"
            )
        if len(temperature_names) != len(voltage_names):
            raise DataSourceError(
                f"'{path.name}' needs one temperature per cell or 'Temperature [degC]'"
            )
        used = data[[*required, *voltage_names, *dict.fromkeys(temperature_names)]]
        if used.isna().any(axis=None):
            raise DataSourceError(f"'{path.name}' has missing values")
        time = data["Time [s]"].to_numpy(dtype=float)
        if len(time) < 2 or np.any(np.diff(time) <= 0):
            raise DataSourceError(f"Time in '{path.name}' must increase strictly")

        self.n_series = len(voltage_names)
        interval = min(float(np.median(np.diff(time))), control_interval)
        self.dt = control_interval / np.ceil(control_interval / interval - 1e-9)
        self._time = time - time[0]
        self._current = data["Current [A]"].to_numpy(dtype=float)
        self._voltages = data[voltage_names].to_numpy(dtype=float)
        self._temperatures = data[temperature_names].to_numpy(dtype=float) + KELVIN
        if "Requested power [W]" in data:
            self._power = data["Requested power [W]"].to_numpy(dtype=float)
        else:
            self._power = self._current * self._voltages.sum(axis=1)
        self._now = 0.0

    @staticmethod
    def _cell_columns(data: pd.DataFrame, quantity: str) -> list[str]:
        names = []
        while f"Cell {len(names) + 1} {quantity}" in data:
            names.append(f"Cell {len(names) + 1} {quantity}")
        return names

    def _hold(self, values: np.ndarray, times: np.ndarray) -> np.ndarray:
        # A logged current describes the interval that ends at its time stamp.
        index = np.searchsorted(self._time, np.asarray(times) - 1e-9)
        return values[np.clip(index, 0, len(values) - 1)]

    def read(self) -> Measurement:
        def interpolate(table):
            return np.array(
                [np.interp(self._now, self._time, column) for column in table.T]
            )

        return Measurement(
            time=self._now,
            current=float(self._hold(self._current, self._now)),
            cell_voltages=interpolate(self._voltages),
            cell_temperatures=interpolate(self._temperatures),
        )

    def advance(self, current: float, balancing: np.ndarray) -> Measurement:
        self._now += self.dt
        return self.read()

    def requested_power(self, times: np.ndarray) -> np.ndarray:
        return self._hold(self._power, times)

    @property
    def finished(self) -> bool:
        return self._now >= self._time[-1] - 1e-9


def initial_soc_from_voltage(
    parameter_values: ParameterValues, measurement: Measurement
) -> np.ndarray:
    """
    Estimate the initial SOC by inverting the open-circuit voltage curve.

    The estimate is only accurate when the pack is close to rest.

    Parameters
    ----------
    parameter_values : ParameterValues
        Parameters with the open-circuit voltage table.
    measurement : Measurement
        First measurement.

    Returns
    -------
    numpy.ndarray
        State of charge of each cell group.
    """
    table = parameter_values["OCV table"]
    n_parallel = parameter_values["Number of cells in parallel"]
    resistance = parameter_values["RC table"]["Ohmic resistance [Ohm]"].median()
    voltage = measurement.cell_voltages + resistance * measurement.current / n_parallel
    return np.interp(voltage, table["Open-circuit voltage [V]"], table["SOC"])


def initial_soc_deviation(
    parameter_values: ParameterValues, soc: np.ndarray, voltage_error: float = 0.01
) -> np.ndarray:
    """
    Return the uncertainty of an SOC that was read from the open-circuit voltage.

    On the flat part of an LFP curve a small voltage error hides a large SOC error.

    Parameters
    ----------
    parameter_values : ParameterValues
        Parameters with the open-circuit voltage table.
    soc : numpy.ndarray
        Estimated state of charge.
    voltage_error : float, optional
        Assumed error of the open-circuit voltage [V].
    """
    table = parameter_values["OCV table"]
    grid = table["SOC"].to_numpy()
    ocv = table["Open-circuit voltage [V]"].to_numpy()
    # A local slope would miss the plateau when the guess lies just beside it.
    voltage = np.interp(soc, grid, ocv)
    errors = [
        np.abs(np.interp(voltage + shift, ocv, grid) - soc)
        for shift in (-voltage_error, voltage_error)
    ]
    return np.clip(np.maximum(*errors), 0.02, 0.3)
