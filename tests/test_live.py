from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from bms_mpc_dashboard.app.application import create_app, make_status
from bms_mpc_dashboard.can_protocol import (
    CELLS,
    DEFAULT_BASE_ID,
    FAULTS,
    Scan,
    ScanDecoder,
    encode_scan,
)
from bms_mpc_dashboard.engine import ControlLoop
from bms_mpc_dashboard.exceptions import DataSourceError, ParameterError
from bms_mpc_dashboard.live import CANSettings, CANSource
from bms_mpc_dashboard.parameters import KELVIN, ParameterValues
from bms_mpc_dashboard.plant import PackPlant
from bms_mpc_dashboard.session import LIVE, DashboardSession, SessionConfig
from bms_mpc_dashboard.sources import (
    LinkStatus,
    SimulatedSource,
    initial_soc_deviation,
    initial_soc_from_voltage,
)
from bms_mpc_dashboard.virtual_device import VirtualDevice

ROOT = Path(__file__).parents[1]
BRIDGE = ROOT / "firmware" / "can_bridge"


def make_scan(uptime=0, current=0.0, voltage=3.3, n_cells=26, **changes):
    values = {
        "uptime": uptime,
        "cell_voltages": voltage + 0.001 * np.arange(n_cells),
        "temperatures": KELVIN + 20 + np.arange(13.0),
        "current": current,
        "balancing": np.arange(n_cells) % 5 == 0,
    }
    return Scan(**values | changes)


def feed(source, scan):
    for offset, data in encode_scan(scan):
        source.process(offset, data)


@pytest.fixture
def source(request):
    source = CANSource(CANSettings("virtual", request.node.name), timeout=0.05)
    yield source
    source.close()


def test_scan_round_trip():
    scan = make_scan(
        uptime=2**32 + 5, current=-12.345, faults=(FAULTS[0], FAULTS[7]), counter=300
    )
    scan.cell_voltages[3] = np.nan
    scan.cell_voltages[4] = -0.5  # a bus bar can give a negative voltage
    frames = encode_scan(scan)
    assert len(frames) == 3 + 7 + 4
    assert all(len(data) == 8 for _, data in frames)
    decoder = ScanDecoder()
    results = [decoder.add(offset, data) for offset, data in frames]
    assert results[:-1] == [None] * (len(frames) - 1)
    decoded = results[-1]
    np.testing.assert_allclose(decoded.cell_voltages, scan.cell_voltages, atol=1.01e-4)
    np.testing.assert_allclose(decoded.temperatures, scan.temperatures, atol=0.051)
    np.testing.assert_array_equal(decoded.balancing, scan.balancing)
    assert decoded.current == pytest.approx(-12.345)
    assert (decoded.uptime, decoded.counter) == (5, 300 % 256)
    assert decoded.faults == scan.faults


def test_incomplete_scans_are_dropped():
    decoder = ScanDecoder()
    first, second = encode_scan(make_scan(counter=1)), encode_scan(make_scan(counter=2))
    without_cells = [frame for frame in first if frame[0] != CELLS + 2]
    assert not any(decoder.add(*frame) for frame in without_cells)
    # The end of one scan must not close the next one.
    assert not any(decoder.add(*frame) for frame in [*second[:-1], first[-1]])
    assert decoder.n_rejected == 2
    assert decoder.add(*second[-1]) is None
    assert [decoder.add(*frame) for frame in second][-1] is not None


def test_dbc_describes_the_protocol():
    cantools = pytest.importorskip("cantools")
    database = cantools.database.load_file(BRIDGE / "bms_can_bridge.dbc")
    scan = make_scan(uptime=1234, current=-5.5, faults=(FAULTS[4],), counter=9)
    signals = {}
    for offset, data in encode_scan(scan):
        signals |= database.decode_message(DEFAULT_BASE_ID + offset, data)
    assert signals["Uptime"] == 1234
    assert signals["PackCurrent"] == pytest.approx(-5.5)
    assert signals["Cell26Voltage"] == pytest.approx(3.325)
    assert signals["Sensor13Temperature"] == pytest.approx(32)
    assert signals["FaultAfeCommunication"] == 1
    assert signals["FaultContactorOpen"] == 0
    assert signals["ScanCounter"] == signals["EndCounter"] == 9
    assert signals["CurrentValid"] == 1


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_firmware_sends_the_same_frames(tmp_path):
    library = tmp_path / "bridge.so"
    flags = ["-std=c99", "-Wall", "-Wextra", "-Wconversion", "-Werror"]
    source = BRIDGE / "bms_can_bridge.c"
    command = ["gcc", *flags, "-shared", "-fPIC", str(source), "-o", str(library)]
    subprocess.run(command, check=True)

    class CScan(ctypes.Structure):
        _fields_ = (
            ("uptime_ms", ctypes.c_uint32),
            ("n_cells", ctypes.c_uint8),
            ("n_temperatures", ctypes.c_uint8),
            ("cell_voltage", ctypes.c_int16 * 28),
            ("temperature", ctypes.c_int16 * 16),
            ("current_mA", ctypes.c_int32),
            ("current_valid", ctypes.c_bool),
            ("stack_voltage_mV", ctypes.c_uint32),
            ("balancing_mask", ctypes.c_uint32),
            ("faults", ctypes.c_uint16),
        )

    voltages = np.append(np.arange(16000, 16025), -2500).astype(int)
    temperatures = np.append(np.arange(200, 212), -105)
    c_scan = CScan(
        uptime_ms=4_000_000_000,
        n_cells=26,
        n_temperatures=13,
        cell_voltage=tuple(int(v) for v in voltages),
        temperature=tuple(int(v) for v in temperatures),
        current_mA=-45678,
        current_valid=True,
        stack_voltage_mV=85900,
        balancing_mask=1 << 25 | 1,
        faults=0b10000001,
    )
    frames = []
    callback = ctypes.CFUNCTYPE(
        ctypes.c_bool, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8)
    )(lambda i, data: frames.append((i, bytes(data[:8]))) or True)
    send = ctypes.CDLL(str(library)).bms_can_send_scan
    send.restype = ctypes.c_bool
    send.argtypes = [ctypes.POINTER(CScan), ctypes.c_uint8, type(callback)]
    assert send(ctypes.byref(c_scan), 77, callback)
    expected = encode_scan(
        Scan(
            uptime=4_000_000_000,
            cell_voltages=voltages * 2e-4,
            temperatures=temperatures * 0.1 + KELVIN,
            current=-45.678,
            stack_voltage=85.9,
            balancing=np.isin(np.arange(26), (0, 25)),
            faults=(FAULTS[0], FAULTS[7]),
            counter=77,
        )
    )
    assert frames == [(DEFAULT_BASE_ID + offset, data) for offset, data in expected]
    c_scan.n_cells = 29
    assert not send(ctypes.byref(c_scan), 0, callback)


def test_resampling_conserves_charge(source):
    rng = np.random.default_rng(0)
    times = np.cumsum(rng.integers(50, 400, 200)) + 2**32 - 9000  # the clock wraps
    currents = np.round(rng.uniform(-50, 50, 200), 3)
    for when, current in zip(times, currents, strict=True):
        feed(source, make_scan(int(when), current))
    n_samples = int((times[-1] - times[0]) // 1000)
    assert source.wait_ready(n_samples, 0)
    assert not source.wait_ready(n_samples + 1, 0)
    samples = [source.advance(0.0, None) for _ in range(n_samples)]
    np.testing.assert_allclose([s.time for s in samples], np.arange(1, n_samples + 1))
    elapsed = (times - times[0]) / 1000
    grid = np.union1d(elapsed[elapsed < n_samples], [n_samples])
    charge = np.trapezoid(np.interp(grid, elapsed, currents), grid)
    assert sum(s.current for s in samples) == pytest.approx(charge, abs=1e-6)


def test_short_gap_is_interpolated_and_long_gap_stops(source):
    feed(source, make_scan(0, 10.0, voltage=3.2))
    feed(source, make_scan(4000, 10.0, voltage=3.6))
    assert source.link_status.n_interpolated == 3
    assert source.wait_ready(4, 0)
    assert source.advance(0, None).cell_voltages[0] == pytest.approx(3.3)
    feed(source, make_scan(30_000))
    for _ in range(3):  # the samples before the gap stay usable
        source.advance(0, None)
    with pytest.raises(DataSourceError, match="stopped for over"):
        source.wait_ready(1, 0)


def test_device_reset_is_detected(source):
    feed(source, make_scan(50_000))
    feed(source, make_scan(100))
    with pytest.raises(DataSourceError, match="reset"):
        source.wait_ready(1, 0)


def test_invalid_readings(source):
    scan = make_scan(0, current=None)
    scan.temperatures[0] = np.nan
    feed(source, scan)
    first = source.read()
    assert first.current == 0
    # Sensor 1 serves cells 1 and 2, and falls back to the hottest reading.
    assert first.cell_temperatures[:3] - KELVIN == pytest.approx([32, 32, 21])
    assert len(source.link_status.warnings) == 2
    scan = make_scan(100)
    scan.cell_voltages[5] = np.nan
    feed(source, scan)
    assert (source.link_status.n_scans, source.link_status.n_rejected) == (1, 1)


def test_silent_bus_gives_clear_error(source):
    with pytest.raises(DataSourceError, match="No valid scan"):
        source.restart()


@pytest.mark.parametrize("base_id", [0x501, 0x800])
def test_bad_base_identifier(base_id):
    with pytest.raises(DataSourceError, match="multiple"):
        CANSource(CANSettings("virtual", "bad", base_id=base_id))


def test_estimator_follows_the_virtual_lfp_pack(source):
    param = ParameterValues.lfp_pack()
    device = VirtualDevice(source.settings, param, initial_soc=0.3)
    feed(source, device.next_scan())
    first = source.read()
    soc = initial_soc_from_voltage(param, first)
    deviation = initial_soc_deviation(param, soc)
    loop = ControlLoop(param, source, soc, 303.15, initial_soc_deviation=deviation)
    for _ in range(30):
        while not source.wait_ready(loop.samples_per_step, 0):
            feed(source, device.next_scan())
        record = loop.step()
    assert all(r["Solver success"] for r in loop.records)
    assert record["Trip reason"] == ""
    error = np.abs(record["SOC estimates"] - device.plant.soc)
    assert (error < 3 * record["SOC deviations"] + 0.01).all()
    assert error.max() < 0.05


def test_live_session_over_a_virtual_bus():
    param = ParameterValues.lfp_pack()
    settings = CANSettings("virtual", "session")
    source, device = CANSource(settings), VirtualDevice(settings, param)
    device.start()
    session = DashboardSession(
        SessionConfig(scenario=LIVE), parameter_values=param, live_source=source
    )
    create_app(session).layout()
    session.start()
    deadline = time.monotonic() + 25
    while not session.snapshot().records and time.monotonic() < deadline:
        time.sleep(0.1)
    snapshot = session.snapshot()
    assert len(snapshot.records) == 1
    assert not snapshot.is_controllable
    assert not snapshot.link.is_stale
    device.close()
    source._received_at -= 60
    assert make_status(session.snapshot())[1] == "serious"
    session.restart()
    assert "No valid scan" in session.snapshot().error
    session.configure(scenario="boat_trip")
    assert session.snapshot().error == ""
    session.close()


def test_cell_count_must_match_the_pack():
    param = ParameterValues.lfp_pack()
    settings = CANSettings("virtual", "mismatch")
    source, device = CANSource(settings), VirtualDevice(settings, param)
    device.start()
    with pytest.raises(DataSourceError, match="8 cells, but the pack has 14"):
        DashboardSession(SessionConfig(scenario=LIVE), live_source=source)
    device.close()
    source.close()


def test_hardware_fault_is_shown(param):
    session = DashboardSession()
    session.loop.step()
    snapshot = session.snapshot()
    snapshot.is_running = True
    snapshot.link = LinkStatus(0.1, False, faults=("over-current",))
    assert make_status(snapshot) == ("✕ BMS reports: over-current", "critical")


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.json")))
def test_example_packs(path):
    param = ParameterValues.from_file(path)
    assert param["Number of cells in series"] == json.loads(path.read_text()).get(
        "Number of cells in series"
    )


def test_lfp_tables_scale_with_capacity():
    small, large = ParameterValues.lfp_pack(10.0), ParameterValues.lfp_pack(100.0)
    name = "Ohmic resistance [Ohm]"
    ratio = small["RC table"][name] / large["RC table"][name]
    np.testing.assert_allclose(ratio, 10)
    # The same C-rate must give the same voltage drop.
    drops = [
        p["RC table"][name][5] * p["Maximum cell discharge current [A]"]
        for p in (small, large)
    ]
    assert drops[0] == pytest.approx(drops[1])


@pytest.mark.parametrize(
    "text, message",
    [
        ("{", "Cannot read"),
        ("[]", "one JSON object"),
        ('{"Template": "nmc"}', "must be lgm50 or lfp"),
        ('{"Template": "lfp", "Capacity": 1}', "Unknown parameters"),
        ('{"Template": "lfp", "OCV table": "no.csv"}', "Cannot read the OCV"),
    ],
)
def test_bad_pack_file(tmp_path, text, message):
    path = tmp_path / "pack.json"
    path.write_text(text)
    with pytest.raises(ParameterError, match=message):
        ParameterValues.from_file(path)


def test_lfp_closed_loop():
    param = ParameterValues.lfp_pack()
    plant = PackPlant(param, 0.5, 303.15, seed=1)
    source = SimulatedSource(plant, lambda t: np.full_like(t, 1000.0))
    loop = ControlLoop(param, source, plant.soc, 303.15)
    for _ in range(20):
        record = loop.step()
    assert record["Solver success"]
    assert record["Power [W]"] == pytest.approx(1000, rel=0.03)
