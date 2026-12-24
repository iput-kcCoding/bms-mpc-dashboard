import numpy as np
from bms_mpc_dashboard.app.application import create_app
from bms_mpc_dashboard.scenarios import SCENARIOS, Scenario
from bms_mpc_dashboard.session import DashboardSession, SessionConfig


def ferry(time):
    """Return 3 kW for ten minutes, then charge with 2 kW for five minutes."""
    return np.where(time % 900 < 600, 3000.0, -2000.0)


SCENARIOS["ferry"] = Scenario(
    label="Short ferry crossing",
    request=ferry,
    initial_soc=0.7,
    ambient_temperature_degC=30.0,
    duration=7200.0,
)
session = DashboardSession(SessionConfig(scenario="ferry"))

if __name__ == "__main__":
    session.start()
    create_app(session).run(port=8050)
