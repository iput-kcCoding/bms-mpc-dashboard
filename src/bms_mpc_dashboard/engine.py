"""Control loop: measure, estimate, find limits, solve the MPC, apply the current."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from bms_mpc_dashboard.controller import MPCSettings, MPCSolution, PowerTrackingMPC
from bms_mpc_dashboard.estimator import CellEKF
from bms_mpc_dashboard.limits import (
    CurrentLimitCalculator,
    CurrentLimits,
    OperatingLimits,
)
from bms_mpc_dashboard.parameters import KELVIN, ParameterValues
from bms_mpc_dashboard.sources import DataSource

logger = logging.getLogger(__name__)


class ControlLoop:
    """
    Closed-loop battery management with MPC.

    Current and power are positive on discharge.

    Parameters
    ----------
    parameter_values : ParameterValues
        Cell and pack parameters used by the estimator and the MPC.
    source : DataSource
        Simulated pack or recorded log.
    initial_soc : numpy.ndarray
        Initial guess of the state of charge of each cell group.
    ambient_temperature : float
        Ambient temperature [K].
    settings : MPCSettings, optional
        Controller settings.
    limits : OperatingLimits, optional
        Operating limits, which can be changed while the loop runs.
    initial_soc_deviation : numpy.ndarray, optional
        Standard deviation of the initial guess of each cell group.

    Attributes
    ----------
    records : list of dict
        One dictionary of variables for each completed control step.
    solution : MPCSolution or None
        Latest MPC solution.
    trip_reason : str or None
        Why the protection opened the contactor, if it did.
    """

    def __init__(
        self,
        parameter_values: ParameterValues,
        source: DataSource,
        initial_soc: np.ndarray,
        ambient_temperature: float,
        settings: MPCSettings | None = None,
        limits: OperatingLimits | None = None,
        initial_soc_deviation: np.ndarray | None = None,
    ):
        self.parameter_values = parameter_values
        self.source = source
        self.settings = settings or MPCSettings()
        self.limits = limits or OperatingLimits()
        self.controller = PowerTrackingMPC(parameter_values, self.settings)
        self._limit_calculator = CurrentLimitCalculator(parameter_values)
        self.samples_per_step = round(self.settings.dt / source.dt)
        first = source.read()
        self.estimator = CellEKF(
            parameter_values,
            initial_soc,
            first.cell_temperatures,
            ambient_temperature,
            source.dt,
            initial_soc_deviation,
        )
        self._measurement = first
        self._previous_current = 0.0
        self.records: list[dict] = []
        self.solution: MPCSolution | None = None
        self.trip_reason: str | None = None

    @property
    def time(self) -> float:
        """Present time [s]."""
        return self._measurement.time

    def _solve(self, requested: np.ndarray, peak: CurrentLimits) -> MPCSolution:
        states = self.estimator.model_states
        resistance_scale = self.estimator.resistance_scale
        low = states[:, peak.lowest_cell].copy()
        high = states[:, peak.highest_cell].copy()
        # The extreme cell for voltage need not be the extreme one for SOC or heat.
        low[0], high[0] = states[0].min(), states[0].max()
        low[3] = high[3] = states[3].max()
        return self.controller.solve(
            (low, high),
            (resistance_scale[peak.lowest_cell], resistance_scale[peak.highest_cell]),
            self.estimator.ambient_temperature,
            requested,
            self._previous_current,
            self.limits,
        )

    def _check_protection(self) -> None:
        param, measurement = self.parameter_values, self._measurement
        voltages = measurement.cell_voltages
        temperatures = measurement.cell_temperatures
        checks = {
            "over-voltage": voltages > param["Over-voltage trip [V]"],
            "under-voltage": voltages < param["Under-voltage trip [V]"],
            "over-temperature": temperatures > param["Over-temperature trip [K]"],
        }
        for name, violated in checks.items():
            if violated.any() and self.trip_reason is None:
                self.trip_reason = f"Cell {int(np.argmax(violated)) + 1} {name}"
                logger.warning("Protection trip: %s", self.trip_reason)

    def _active_limits(self, solution: MPCSolution, requested: float) -> list[str]:
        """Name the limits that hold the planned power below the request."""
        param, limits = self.parameter_values, self.limits
        n_parallel = param["Number of cells in parallel"]
        cell_current = solution.current / n_parallel
        v_max = param["Upper voltage cut-off [V]"] - limits.voltage_margin
        v_min = param["Lower voltage cut-off [V]"] + limits.voltage_margin
        charging = requested < 0
        if charging:
            bound = param["Maximum cell charge current [A]"]
            checks = {
                "current": cell_current.min() < -0.999 * bound,
                "voltage": solution.voltage_high.max() > v_max - 1e-3,
                "SOC": solution.states_high[0].max() > limits.soc_max - 1e-3,
            }
        else:
            bound = param["Maximum cell discharge current [A]"]
            checks = {
                "current": cell_current.max() > 0.999 * bound,
                "voltage": solution.voltage_low.min() < v_min + 1e-3,
                "SOC": solution.states_low[0].min() < limits.soc_min + 1e-3,
            }
        hottest = solution.states_high[3].max()
        checks["temperature"] = hottest > limits.temperature_max - 0.05
        return [name for name, is_active in checks.items() if is_active]

    def step(self) -> dict:
        """
        Run one control interval.

        Returns
        -------
        dict
            Variables of this step, also appended to ``records``.
        """
        param, estimator, source = self.parameter_values, self.estimator, self.source
        settings = self.settings
        times = self.time + settings.dt * np.arange(settings.horizon)
        requested = source.requested_power(times + 1e-6)
        peak = self._limit_calculator.calculate(
            estimator.model_states,
            estimator.resistance_scale,
            estimator.ambient_temperature,
            self.limits,
        )
        solution = self.solution = self._solve(requested, peak)
        voltage = self._measurement.cell_voltages.sum()
        if solution.success:
            command = float(solution.current[0])
        else:
            # Fall back to the request, clipped to the peak-current limits.
            command = float(
                np.clip(requested[0] / voltage, -peak.charge, peak.discharge)
            )

        soc = estimator.soc
        balancing = soc - soc.min() > param["Balancing SOC threshold"]
        if self.trip_reason is not None:
            command = 0.0
            balancing[:] = False
        currents = []
        for _ in range(self.samples_per_step):
            self._measurement = source.advance(command, balancing)
            measured = self._measurement
            currents.append(measured.current)
            if measured.balancing is not None:
                balancing = measured.balancing
            is_bled = source.is_controllable or measured.balancing is not None
            bleed = param["Balancing current [A]"] * balancing * is_bled
            estimator.update(
                measured.current + bleed,
                measured.cell_voltages,
                measured.cell_temperatures,
            )
            self._check_protection()
            if self.trip_reason is not None and source.is_controllable:
                command = 0.0
        measured = self._measurement
        current = float(np.mean(currents))
        self._previous_current = command if source.is_controllable else current
        power = measured.current * measured.cell_voltages.sum()

        shortfall = abs(requested[0]) - abs(solution.current[0] * voltage)
        is_limited = shortfall > 0.03 * abs(requested[0]) and abs(requested[0]) > 1
        true_soc = source.true_soc
        record = {
            "Time [s]": measured.time,
            "Requested power [W]": float(requested[0]),
            "Requested current [A]": float(requested[0] / voltage),
            "Power [W]": float(power),
            "Current [A]": current,
            "MPC current [A]": float(solution.current[0]),
            "Charge current limit [A]": peak.charge,
            "Discharge current limit [A]": peak.discharge,
            "Pack voltage [V]": float(measured.cell_voltages.sum()),
            "Cell voltages [V]": measured.cell_voltages,
            "Cell temperatures [degC]": measured.cell_temperatures - KELVIN,
            "SOC estimates": estimator.soc,
            "SOC deviations": estimator.soc_deviation,
            "True SOC": np.full_like(soc, np.nan) if true_soc is None else true_soc,
            "Resistance scales": estimator.resistance_scale,
            "Balancing": balancing,
            "Solve time [s]": solution.solve_time,
            "Solver iterations": solution.iterations,
            "Solver status": solution.status,
            "Solver success": solution.success,
            "Maximum slack": solution.max_slack,
            "Active limits": self._active_limits(solution, requested[0])
            if is_limited
            else [],
            "Trip reason": self.trip_reason or "",
        }
        self.records.append(record)
        return record

    def to_dataframe(self) -> pd.DataFrame:
        """
        Return the log as a table with one column per scalar.

        The table can be saved as CSV and replayed with ``CSVReplaySource``.
        """
        per_cell = {
            "Cell voltages [V]": "voltage [V]",
            "Cell temperatures [degC]": "temperature [degC]",
            "SOC estimates": "SOC estimate",
            "SOC deviations": "SOC standard deviation",
            "True SOC": "true SOC",
            "Resistance scales": "resistance scale",
            "Balancing": "balancing",
        }
        rows = []
        for record in self.records:
            row = {}
            for name, value in record.items():
                if name in per_cell:
                    for i, item in enumerate(value, start=1):
                        row[f"Cell {i} {per_cell[name]}"] = item
                elif isinstance(value, list):
                    row[name] = " ".join(value)
                else:
                    row[name] = value
            rows.append(row)
        return pd.DataFrame(rows)
