"""
CAN protocol between a BMS microcontroller and the dashboard.

A battery cell controller such as the NXP BMA7426 speaks SPI or TPL, not CAN. A
microcontroller reads it and publishes each scan with the frames defined here. The
protocol belongs to this project; it is not an NXP protocol.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from bms_mpc_dashboard.exceptions import DataSourceError
from bms_mpc_dashboard.parameters import KELVIN

PROTOCOL_VERSION = 1
DEFAULT_BASE_ID = 0x500
MAX_CELLS = 28
MAX_TEMPERATURES = 16

# Offsets from the base identifier. END comes last and closes the scan.
STATUS, PACK, END = 0x00, 0x01, 0x02
CELLS, TEMPERATURES = 0x10, 0x20
N_IDENTIFIERS = 0x30

INVALID = -32768
VOLTAGE_STEP = 2e-4  # [V], finer than the typical accuracy of the BMA7426
TEMPERATURE_STEP = 0.1  # [K]

CURRENT_VALID = 0x01
FAULTS = (
    "cell over-voltage",
    "cell under-voltage",
    "over-temperature",
    "over-current",
    "AFE communication",
    "AFE internal",
    "open cell wire",
    "contactor open",
)


@dataclass
class Scan:
    """
    One complete set of readings from the hardware.

    Parameters
    ----------
    uptime : int
        Clock of the microcontroller [ms], which wraps at 32 bits.
    cell_voltages : numpy.ndarray
        Cell voltages [V], NaN where the reading is invalid.
    temperatures : numpy.ndarray
        Sensor temperatures [K], NaN where the reading is invalid.
    current : float or None
        Pack current [A], positive on discharge. None without a current sensor.
    stack_voltage : float
        Pack voltage measured separately from the cells [V].
    balancing : numpy.ndarray of bool
        Cells with an active balancing switch.
    faults : tuple of str
        Active faults, from ``FAULTS``.
    counter : int
        Number of the scan, modulo 256.
    """

    uptime: int
    cell_voltages: np.ndarray
    temperatures: np.ndarray
    current: float | None = None
    stack_voltage: float = 0.0
    balancing: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    faults: tuple[str, ...] = ()
    counter: int = 0


def _pack_values(values: np.ndarray, step: float) -> list[bytes]:
    scaled = np.round(np.asarray(values, dtype=float) / step)
    scaled = np.where(np.isfinite(scaled), np.clip(scaled, -32767, 32767), INVALID)
    padding = -len(scaled) % 4
    scaled = np.append(scaled, np.full(padding, INVALID)).astype(int)
    return [struct.pack("<4h", *row) for row in scaled.reshape(-1, 4)]


def encode_scan(scan: Scan) -> list[tuple[int, bytes]]:
    """
    Encode a scan as pairs of identifier offset and data, in the order to be sent.

    Parameters
    ----------
    scan : Scan
        Readings to encode.
    """
    n_cells, n_temperatures = len(scan.cell_voltages), len(scan.temperatures)
    if not 1 <= n_cells <= MAX_CELLS or not 1 <= n_temperatures <= MAX_TEMPERATURES:
        raise DataSourceError("The number of cells or temperature sensors is too large")
    counter = scan.counter & 0xFF
    header = (scan.uptime & 0xFFFFFFFF, counter, n_cells, n_temperatures)
    frames = [(STATUS, struct.pack("<I4B", *header, PROTOCOL_VERSION))]
    current = 0 if scan.current is None else round(1e3 * scan.current)
    pack = struct.pack("<iI", current, round(1e3 * scan.stack_voltage))
    frames.append((PACK, pack))
    for i, data in enumerate(_pack_values(scan.cell_voltages, VOLTAGE_STEP)):
        frames.append((CELLS + i, data))
    celsius = np.asarray(scan.temperatures) - KELVIN
    for i, data in enumerate(_pack_values(celsius, TEMPERATURE_STEP)):
        frames.append((TEMPERATURES + i, data))
    balancing = sum(1 << i for i, active in enumerate(scan.balancing) if active)
    faults = sum(1 << i for i, name in enumerate(FAULTS) if name in scan.faults)
    flags = 0 if scan.current is None else CURRENT_VALID
    frames.append((END, struct.pack("<IHBB", balancing, faults, counter, flags)))
    return frames


class ScanDecoder:
    """
    Assemble frames into scans and drop every scan that is not complete.

    Attributes
    ----------
    n_rejected : int
        Number of dropped scans.
    """

    def __init__(self) -> None:
        self.n_rejected = 0
        self._frames: dict[int, bytes] = {}

    def add(self, offset: int, data: bytes) -> Scan | None:
        """
        Add one frame.

        Parameters
        ----------
        offset : int
            Identifier relative to the base identifier.
        data : bytes
            Payload of the frame.

        Returns
        -------
        Scan or None
            The scan, if this frame completes one.
        """
        if len(data) < 8:  # a CAN FD frame may be padded, never shorter
            return None
        if offset == STATUS:
            if self._frames:
                self.n_rejected += 1
            self._frames = {STATUS: bytes(data)}
        elif self._frames:  # wait for the start of a scan
            self._frames[offset] = bytes(data)
            if offset == END:
                scan = self._decode(self._frames)
                self.n_rejected += scan is None
                self._frames = {}
                return scan
        return None

    @staticmethod
    def _decode(frames: dict[int, bytes]) -> Scan | None:
        uptime, counter, n_cells, n_temperatures, version = struct.unpack(
            "<I4B", frames[STATUS][:8]
        )
        if version != PROTOCOL_VERSION:
            raise DataSourceError(
                f"The device uses protocol version {version}, not {PROTOCOL_VERSION}"
            )
        if not 1 <= n_cells <= MAX_CELLS or not 1 <= n_temperatures <= MAX_TEMPERATURES:
            return None
        balancing, faults, end_counter, flags = struct.unpack("<IHBB", frames[END][:8])

        def unpack(first, count, step):
            offsets = range(first, first + (count + 3) // 4)
            if any(offset not in frames for offset in offsets):
                return None
            raw = np.concatenate(
                [np.frombuffer(frames[offset][:8], "<i2") for offset in offsets]
            )[:count]
            return np.where(raw == INVALID, np.nan, raw * step)

        voltages = unpack(CELLS, n_cells, VOLTAGE_STEP)
        celsius = unpack(TEMPERATURES, n_temperatures, TEMPERATURE_STEP)
        is_complete = voltages is not None and celsius is not None and PACK in frames
        if not is_complete or end_counter != counter:
            return None
        current, stack_voltage = struct.unpack("<iI", frames[PACK][:8])
        return Scan(
            uptime=uptime,
            cell_voltages=voltages,
            temperatures=celsius + KELVIN,
            current=1e-3 * current if flags & CURRENT_VALID else None,
            stack_voltage=1e-3 * stack_voltage,
            balancing=np.array([bool(balancing >> i & 1) for i in range(n_cells)]),
            faults=tuple(name for i, name in enumerate(FAULTS) if faults >> i & 1),
            counter=counter,
        )
