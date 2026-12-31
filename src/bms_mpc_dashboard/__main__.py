"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging

from bms_mpc_dashboard.app.application import create_app
from bms_mpc_dashboard.can_protocol import DEFAULT_BASE_ID
from bms_mpc_dashboard.exceptions import DashboardError, DataSourceError
from bms_mpc_dashboard.live import CANSettings, CANSource
from bms_mpc_dashboard.parameters import ParameterValues
from bms_mpc_dashboard.scenarios import SCENARIOS
from bms_mpc_dashboard.session import LIVE, REPLAY, DashboardSession, SessionConfig
from bms_mpc_dashboard.virtual_device import VirtualDevice


def _add_can_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("live hardware, listen only")
    group.add_argument(
        "--can",
        metavar="INTERFACE:CHANNEL",
        help="read a BMS over CAN, e.g. socketcan:can0; 'demo' starts a virtual BMS",
    )
    group.add_argument("--can-bitrate", type=int, default=500_000)
    group.add_argument(
        "--can-base-id", type=lambda text: int(text, 0), default=DEFAULT_BASE_ID
    )


def _connect(
    args: argparse.Namespace, param: ParameterValues
) -> tuple[CANSource, VirtualDevice | None]:
    is_demo = args.can == "demo"
    interface, _, channel = ("virtual:demo" if is_demo else args.can).partition(":")
    if not channel:
        raise DataSourceError("--can needs INTERFACE:CHANNEL, e.g. socketcan:can0")
    settings = CANSettings(interface, channel, args.can_bitrate, args.can_base_id)
    source = CANSource(
        settings, sensor_of_cell=param["Temperature sensor of each cell"]
    )
    device = None
    if is_demo:
        source.label = "Virtual BMS over CAN"
        device = VirtualDevice(settings, param)
        device.start()
    return source, device


def main() -> None:
    """Start the dashboard."""
    parser = argparse.ArgumentParser(
        prog="bms-mpc-dashboard",
        description="Live dashboard for battery management and MPC.",
    )
    parser.add_argument("--scenario", choices=list(SCENARIOS), default="boat_trip")
    parser.add_argument("--replay", metavar="CSV", help="recorded log to replay")
    parser.add_argument(
        "--pack", metavar="JSON", help="pack description; the default is 14s20p LG M50"
    )
    _add_can_arguments(parser)
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="use 0.0.0.0 to allow other computers; there is no login",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    if args.can and args.replay:
        parser.error("choose either --can or --replay")
    scenario = LIVE if args.can else REPLAY if args.replay else args.scenario
    ambient = SCENARIOS[args.scenario].ambient_temperature_degC
    config = SessionConfig(scenario=scenario, ambient_degC=ambient)
    source = None
    try:
        param = ParameterValues.lgm50_pack()
        if args.pack:
            param = ParameterValues.from_file(args.pack)
        if args.can:
            source, _device = _connect(args, param)
        session = DashboardSession(config, args.replay, param, live_source=source)
    except DashboardError as error:
        parser.error(str(error))
    session.start()
    logging.getLogger(__name__).info("Open http://%s:%d", args.host, args.port)
    create_app(session).run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
