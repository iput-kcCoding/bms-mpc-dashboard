"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging

from bms_mpc_dashboard.app.application import create_app
from bms_mpc_dashboard.exceptions import DashboardError
from bms_mpc_dashboard.scenarios import SCENARIOS
from bms_mpc_dashboard.session import REPLAY, DashboardSession, SessionConfig


def main() -> None:
    """Start the dashboard."""
    parser = argparse.ArgumentParser(
        prog="bms-mpc-dashboard",
        description="Live dashboard for battery management and MPC.",
    )
    parser.add_argument("--scenario", choices=list(SCENARIOS), default="boat_trip")
    parser.add_argument("--replay", metavar="CSV", help="recorded log to replay")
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

    scenario = REPLAY if args.replay else args.scenario
    ambient = SCENARIOS[args.scenario].ambient_temperature_degC
    config = SessionConfig(scenario=scenario, ambient_degC=ambient)
    try:
        session = DashboardSession(config, replay_path=args.replay)
    except DashboardError as error:
        parser.error(str(error))
    session.start()
    logging.getLogger(__name__).info("Open http://%s:%d", args.host, args.port)
    create_app(session).run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
