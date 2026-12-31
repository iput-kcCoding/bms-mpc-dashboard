"""Virtual BMS that sends simulated readings over CAN, for tests without hardware."""

from __future__ import annotations

import threading
import time

import numpy as np

from bms_mpc_dashboard.can_protocol import Scan, encode_scan
from bms_mpc_dashboard.live import CANSettings, open_bus
from bms_mpc_dashboard.parameters import ParameterValues
from bms_mpc_dashboard.plant import PackPlant


def pulse_current(times: float, capacity: float) -> float:
    """
    Return a test current [A]: 0.5C discharge, rest, 0.3C charge, rest.

    Parameters
    ----------
    times : float
        Time [s].
    capacity : float
        Pack capacity [A.h].
    """
    phase = times % 240
    if phase < 90:
        return 0.5 * capacity
    return -0.3 * capacity if 120 <= phase < 210 else 0.0


class VirtualDevice:
    """
    Stand-in for a microcontroller that reads a cell controller.

    Parameters
    ----------
    settings : CANSettings
        Bus on which the readings are sent.
    parameter_values : ParameterValues
        Parameters of the simulated pack.
    initial_soc : float, optional
        Mean initial state of charge.
    n_sensors : int, optional
        Number of temperature sensors, 13 at most on the BMA7426.
    period : float, optional
        Time between two scans [s].
    seed : int, optional
        Seed of the cell spread and the noise.
    """

    def __init__(
        self,
        settings: CANSettings,
        parameter_values: ParameterValues,
        initial_soc: float = 0.6,
        n_sensors: int = 4,
        period: float = 0.2,
        seed: int = 0,
    ):
        param = parameter_values
        self.settings = settings
        self.plant = PackPlant(param, initial_soc, 303.15, dt=period, seed=seed)
        self._capacity = (
            param["Cell capacity [A.h]"] * param["Number of cells in parallel"]
        )
        self._n_sensors = n_sensors
        self._counter = 0
        self._closed = threading.Event()
        self._thread: threading.Thread | None = None

    def next_scan(self) -> Scan:
        """Advance the simulated pack by one period and measure it."""
        plant = self.plant
        current = pulse_current(plant.time, self._capacity)
        soc = plant.soc
        threshold = plant.parameter_values["Balancing SOC threshold"]
        balancing = soc - soc.min() > threshold
        plant.step(current, balancing)
        measured = plant.measure(current, balancing)
        self._counter += 1
        cells = np.linspace(0, plant.n_series - 1, self._n_sensors).round().astype(int)
        return Scan(
            uptime=round(1000 * plant.time),
            cell_voltages=measured.cell_voltages,
            temperatures=measured.cell_temperatures[cells],
            current=measured.current,
            stack_voltage=float(measured.cell_voltages.sum()),
            balancing=balancing,
            counter=self._counter,
        )

    def start(self) -> None:
        """Send scans in real time in the background."""
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop sending."""
        self._closed.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _work(self) -> None:
        import can

        bus = open_bus(self.settings)
        start = time.monotonic()
        while not self._closed.is_set():
            for offset, data in encode_scan(self.next_scan()):
                identifier = self.settings.base_id + offset
                bus.send(
                    can.Message(
                        arbitration_id=identifier, data=data, is_extended_id=False
                    )
                )
            self._closed.wait(max(start + self.plant.time - time.monotonic(), 0))
        bus.shutdown()
