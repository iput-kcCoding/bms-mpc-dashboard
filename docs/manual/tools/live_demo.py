"""
Serve the dashboard with a virtual BMS that fails on purpose.

``tools/make_live_screenshots.js`` needs this server. The device works normally for
``NORMAL`` seconds, reports a fault, loses its current sensor, goes silent and returns.
"""

from __future__ import annotations

import time
from dataclasses import replace

from bms_mpc_dashboard.app.application import create_app
from bms_mpc_dashboard.can_protocol import Scan
from bms_mpc_dashboard.live import CANSettings, CANSource
from bms_mpc_dashboard.parameters import ParameterValues
from bms_mpc_dashboard.session import LIVE, DashboardSession, SessionConfig
from bms_mpc_dashboard.virtual_device import VirtualDevice

NORMAL, STAGE, SILENCE = 400.0, 25.0, 20.0


class FailingDevice(VirtualDevice):
    """Virtual device with a fixed sequence of failures."""

    uptime_offset = 0

    def next_scan(self) -> Scan:
        """Return the next scan, changed by the active failure."""
        scan = super().next_scan()
        stage = (self.plant.time - NORMAL) / STAGE
        if stage >= 2:
            if not self.uptime_offset:
                time.sleep(SILENCE)
                self.uptime_offset = round(1000 * SILENCE)
            scan = replace(scan, uptime=scan.uptime + self.uptime_offset)
        elif stage >= 1:
            scan = replace(scan, current=None)
        elif stage >= 0:
            scan = replace(scan, faults=("open cell wire",))
        return scan


def main() -> None:
    """Start the device and the page on port 8050."""
    param = ParameterValues.lfp_pack()
    settings = CANSettings("virtual", "demo")
    source = CANSource(settings)
    source.label = "Virtual BMS over CAN"
    FailingDevice(settings, param).start()
    session = DashboardSession(
        SessionConfig(scenario=LIVE), parameter_values=param, live_source=source
    )
    session.start()
    create_app(session).run(port=8050)


if __name__ == "__main__":
    main()
