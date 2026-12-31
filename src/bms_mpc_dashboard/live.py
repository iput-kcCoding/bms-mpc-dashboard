"""Live data source for a BMS that publishes its readings on a CAN bus."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from bms_mpc_dashboard.can_protocol import (
    DEFAULT_BASE_ID,
    N_IDENTIFIERS,
    Scan,
    ScanDecoder,
)
from bms_mpc_dashboard.exceptions import DataSourceError
from bms_mpc_dashboard.plant import Measurement
from bms_mpc_dashboard.sources import DataSource, LinkStatus

logger = logging.getLogger(__name__)

IDENTIFIER_BLOCK = 0x40


@dataclass
class CANSettings:
    """
    Connection to the CAN adapter.

    Parameters
    ----------
    interface : str
        Interface of python-can, for example "socketcan", "pcan" or "virtual".
    channel : str
        Channel of the interface, for example "can0".
    bitrate : int
        Bit rate [bit/s]. SocketCAN ignores it and uses the rate set in Linux.
    base_id : int
        First 11-bit identifier of the protocol, a multiple of 0x40.
    """

    interface: str = "socketcan"
    channel: str = "can0"
    bitrate: int = 500_000
    base_id: int = DEFAULT_BASE_ID


def open_bus(settings: CANSettings):
    """
    Open a CAN bus with python-can.

    Parameters
    ----------
    settings : CANSettings
        Connection to the CAN adapter.

    Raises
    ------
    DataSourceError
        If python-can is missing or the adapter cannot be opened.
    """
    base_id = settings.base_id
    if base_id % IDENTIFIER_BLOCK or not 0 <= base_id <= 0x7C0:
        raise DataSourceError("The base identifier must be a multiple of 0x40")
    try:
        import can
    except ImportError as error:
        raise DataSourceError(
            'Live data needs python-can: pip install "bms-mpc-dashboard[hardware]"'
        ) from error
    mask = 0x7FF & ~(IDENTIFIER_BLOCK - 1)
    try:
        return can.Bus(
            interface=settings.interface,
            channel=settings.channel,
            bitrate=settings.bitrate,
            can_filters=[{"can_id": base_id, "can_mask": mask, "extended": False}],
        )
    except (can.CanError, OSError, ValueError, ImportError) as error:
        name = f"{settings.interface}:{settings.channel}"
        raise DataSourceError(f"Cannot open {name}: {error}") from error


class CANSource(DataSource):
    """
    Measurements of a real pack, received over CAN.

    The source only listens: it never sends a frame, so the MPC is advisory. Scans may
    arrive at any rate. They are resampled to ``dt`` with the clock of the device.

    Parameters
    ----------
    settings : CANSettings
        Connection to the CAN adapter.
    dt : float, optional
        Sampling time of the measurements [s].
    sensor_of_cell : sequence of int, optional
        Index of the temperature sensor of each cell, from 0. The default spreads the
        sensors evenly over the cells.
    max_gap : float, optional
        Longest interruption that is bridged by interpolation [s].
    timeout : float, optional
        Longest time to wait for the first scan [s].
    """

    is_controllable = False
    max_backlog = 3600

    def __init__(
        self,
        settings: CANSettings,
        dt: float = 1.0,
        sensor_of_cell: list[int] | None = None,
        max_gap: float = 10.0,
        timeout: float = 5.0,
    ):
        self.settings = settings
        self.dt = dt
        self.max_gap = max_gap
        self.timeout = timeout
        self.label = f"Live from {settings.interface}:{settings.channel}"
        self._sensor_of_cell = sensor_of_cell
        self._ready = threading.Condition()
        self._closed = False
        self._clear()
        self._bus = open_bus(settings)
        self._thread = threading.Thread(target=self._receive, daemon=True)
        self._thread.start()

    def _clear(self) -> None:
        self._decoder = ScanDecoder()
        self._samples: deque[Measurement] = deque()
        self._latest: Measurement | None = None
        self._previous: Measurement | None = None
        self._scan: Scan | None = None
        self._error = ""
        self._charge = 0.0
        self._n_samples = 0
        self._n_scans = self._n_invalid = self._n_interpolated = 0
        self._received_at = time.monotonic()

    def restart(self) -> None:
        """
        Start again at time zero with the next scan.

        Raises
        ------
        DataSourceError
            If no complete scan arrives in time.
        """
        with self._ready:
            self._clear()
            self._ready.wait_for(lambda: self._latest or self._error, self.timeout)
            if self._error:
                raise DataSourceError(self._error)
            if self._latest is None:
                n_rejected = self._decoder.n_rejected + self._n_invalid
                raise DataSourceError(
                    f"No valid scan on {self.settings.interface}:"
                    f"{self.settings.channel} within {self.timeout:.0f} s "
                    f"({n_rejected} rejected). Check the wiring, the bit rate and the "
                    "base identifier"
                )

    def close(self) -> None:
        """Stop receiving and release the adapter."""
        self._closed = True
        self._thread.join(timeout=2)
        self._bus.shutdown()

    def _receive(self) -> None:
        while not self._closed:
            try:
                message = self._bus.recv(timeout=0.2)
            except Exception as error:  # drivers raise many different types
                logger.exception("CAN reception failed")
                with self._ready:
                    self._error = f"CAN reception failed: {error}"
                    self._ready.notify_all()
                time.sleep(0.5)
                continue
            if message is None or message.is_error_frame or message.is_extended_id:
                continue
            offset = message.arbitration_id - self.settings.base_id
            if 0 <= offset < N_IDENTIFIERS and not message.is_remote_frame:
                self.process(offset, bytes(message.data))

    def process(self, offset: int, data: bytes) -> None:
        """
        Handle one frame of the protocol.

        Parameters
        ----------
        offset : int
            Identifier relative to the base identifier.
        data : bytes
            Payload of the frame.
        """
        with self._ready:
            if self._error:
                return
            try:
                scan = self._decoder.add(offset, data)
                if scan is not None:
                    self._add_scan(scan)
            except DataSourceError as error:
                self._error = str(error)
            self._ready.notify_all()

    def _cell_temperatures(self, scan: Scan) -> np.ndarray:
        n_cells, sensors = len(scan.cell_voltages), scan.temperatures
        index = self._sensor_of_cell
        if index is None:
            index = np.arange(n_cells) * len(sensors) // n_cells
        elif len(index) != n_cells or not 0 <= min(index) <= max(index) < len(sensors):
            raise DataSourceError(
                f"'Temperature sensor of each cell' does not fit {n_cells} cells and "
                f"{len(sensors)} sensors"
            )
        # A broken sensor must not hide a hot cell, so assume the hottest reading.
        return np.where(np.isnan(sensors), np.nanmax(sensors), sensors)[index]

    def _add_scan(self, scan: Scan) -> None:
        if np.isnan(scan.cell_voltages).any() or np.isnan(scan.temperatures).all():
            self._n_invalid += 1
            return
        previous = self._previous
        elapsed = 0.0
        if previous is not None:
            if len(scan.cell_voltages) != len(previous.cell_voltages):
                raise DataSourceError("The number of cells changed during the run")
            elapsed = ((scan.uptime - self._scan.uptime) & 0xFFFFFFFF) / 1000
            if elapsed == 0:
                return
            if elapsed > self.max_gap:
                raise DataSourceError(
                    f"The data stopped for over {self.max_gap:.0f} s or the device "
                    "was reset. Press Restart to initialise the estimator again"
                )
        measurement = Measurement(
            time=previous.time + elapsed if previous else 0.0,
            current=scan.current or 0.0,
            cell_voltages=scan.cell_voltages,
            cell_temperatures=self._cell_temperatures(scan),
            balancing=scan.balancing,
        )
        if previous is None:
            self._latest = measurement
        else:
            self._resample(previous, measurement)
        self._previous, self._scan = measurement, scan
        self._n_scans += 1
        self._received_at = time.monotonic()

    def _resample(self, start: Measurement, end: Measurement) -> None:
        """Append the samples between two scans, with the mean current of each."""

        def interpolate(name, when):
            first, last = getattr(start, name), getattr(end, name)
            weight = (when - start.time) / (end.time - start.time)
            return first + weight * (last - first)

        begin, current = start.time, start.current
        n_new = 0
        while (boundary := (self._n_samples + 1) * self.dt) <= end.time + 1e-9:
            at_boundary = interpolate("current", boundary)
            self._charge += (boundary - begin) * (current + at_boundary) / 2
            self._samples.append(
                replace(
                    end,
                    time=boundary,
                    current=self._charge / self.dt,
                    cell_voltages=interpolate("cell_voltages", boundary),
                    cell_temperatures=interpolate("cell_temperatures", boundary),
                )
            )
            begin, current, self._charge = boundary, at_boundary, 0.0
            self._n_samples += 1
            n_new += 1
        self._charge += (end.time - begin) * (current + end.current) / 2
        self._n_interpolated += max(n_new - 1, 0)
        if len(self._samples) > self.max_backlog:
            raise DataSourceError("Paused for too long. Press Restart to go on")

    def wait_ready(self, n_samples: int, timeout: float) -> bool:
        with self._ready:
            self._ready.wait_for(
                lambda: len(self._samples) >= n_samples or self._error, timeout
            )
            # Samples that arrived before an error are still valid.
            if len(self._samples) >= n_samples:
                return True
            if self._error:
                raise DataSourceError(self._error)
            return False

    def read(self) -> Measurement:
        if self._latest is None:
            self.restart()
        return self._latest

    def advance(self, current: float, balancing: np.ndarray) -> Measurement:
        if not self.wait_ready(1, self.max_gap + self.dt):
            raise DataSourceError("No data from the device")
        with self._ready:
            self._latest = self._samples.popleft()
            return self._latest

    def requested_power(self, times: np.ndarray) -> np.ndarray:
        # The future load is unknown, so assume that the present power continues.
        latest = self.read()
        return np.full(len(times), latest.current * latest.cell_voltages.sum())

    @property
    def link_status(self) -> LinkStatus:
        with self._ready:
            age = time.monotonic() - self._received_at
            scan, warnings = self._scan, []
            if scan is not None:
                if scan.current is None:
                    warnings.append("no current sensor, 0 A assumed")
                n_broken = int(np.isnan(scan.temperatures).sum())
                if n_broken:
                    warnings.append(f"{n_broken} temperature sensor(s) invalid")
            return LinkStatus(
                age=age,
                is_stale=age > max(3.0, 3 * self.dt),
                faults=scan.faults if scan is not None else (),
                warnings=tuple(warnings),
                n_scans=self._n_scans,
                n_rejected=self._decoder.n_rejected + self._n_invalid,
                n_interpolated=self._n_interpolated,
            )
