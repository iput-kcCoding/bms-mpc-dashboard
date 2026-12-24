from bms_mpc_dashboard.app.application import create_app
from bms_mpc_dashboard.parameters import ParameterValues
from bms_mpc_dashboard.session import DashboardSession

param = ParameterValues.lgm50_pack()
param.update(
    {
        "Number of cells in series": 16,
        "Number of cells in parallel": 10,
        "Cell cooling conductance [W.K-1]": 0.10,
    }
)
session = DashboardSession(parameter_values=param)

if __name__ == "__main__":
    session.start()
    create_app(session, param).run(port=8050)
