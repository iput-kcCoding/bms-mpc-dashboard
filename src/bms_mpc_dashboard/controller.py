"""Nonlinear model predictive controller for the pack current."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import casadi as ca
import numpy as np

from bms_mpc_dashboard.exceptions import ParameterError
from bms_mpc_dashboard.limits import OperatingLimits
from bms_mpc_dashboard.model import TheveninModel
from bms_mpc_dashboard.parameters import ParameterValues

logger = logging.getLogger(__name__)

SOLVER_OPTIONS = {
    "ipopt": {
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": 1e-6,
        "ipopt.max_iter": 100,
        "ipopt.warm_start_init_point": "yes",
        "ipopt.mu_init": 1e-3,
    },
    "sqpmethod": {
        "qpsol": "qrqp",
        "qpsol_options": {
            "print_iter": False,
            "print_header": False,
            "print_info": False,
            "error_on_fail": False,
        },
        "print_header": False,
        "print_iteration": False,
        "print_status": False,
        "max_iter": 50,
        "tol_pr": 1e-6,
        "tol_du": 1e-4,
    },
}


@dataclass
class MPCSettings:
    """
    Settings of the optimal control problem.

    Parameters
    ----------
    horizon : int
        Number of prediction steps N.
    dt : float
        Controller sample time Ts [s].
    tracking_weight : float
        Weight of the squared power error relative to 1C power.
    rate_weight : float
        Weight of the squared current change relative to 1C.
    slack_weight : float
        Penalty per unit of scaled constraint violation, linear and quadratic.
    solver : str
        "ipopt" or "sqpmethod".
    """

    horizon: int = 30
    dt: float = 10.0
    tracking_weight: float = 1.0
    rate_weight: float = 0.1
    slack_weight: float = 100.0
    solver: str = "ipopt"


@dataclass
class MPCSolution:
    """
    Result of one MPC solve.

    Parameters
    ----------
    success : bool
        Whether the solver converged.
    status : str
        Return status of the solver.
    iterations : int
        Number of solver iterations.
    solve_time : float
        Wall-clock time [s].
    cost : float
        Optimal cost.
    max_slack : float
        Largest scaled constraint violation, zero when all limits hold.
    current : numpy.ndarray
        Planned pack current [A], length N.
    states_low, states_high : numpy.ndarray
        Predicted states of the lowest and highest cell, shape (4, N+1).
    voltage_low, voltage_high : numpy.ndarray
        Predicted voltage at the end of each step [V], length N.
    """

    success: bool
    status: str
    iterations: int
    solve_time: float
    cost: float
    max_slack: float
    current: np.ndarray
    states_low: np.ndarray
    states_high: np.ndarray
    voltage_low: np.ndarray
    voltage_high: np.ndarray


class PowerTrackingMPC:
    """
    Track a requested pack power within voltage, SOC, temperature and current limits.

    The pack is represented by its two extreme cells: the one closest to the lower
    voltage limit and the one closest to the upper limit. State limits are softened
    with a penalty, so that a measured violation never makes the problem infeasible.

    Parameters
    ----------
    parameter_values : ParameterValues
        Cell and pack parameters.
    settings : MPCSettings, optional
        Controller settings.
    """

    def __init__(
        self, parameter_values: ParameterValues, settings: MPCSettings | None = None
    ):
        self.parameter_values = parameter_values
        self.settings = settings or MPCSettings()
        if self.settings.solver not in SOLVER_OPTIONS:
            raise ParameterError(
                f"Unknown solver '{self.settings.solver}', "
                f"choose from {sorted(SOLVER_OPTIONS)}"
            )
        self._build()
        self._guess: dict[str, np.ndarray] | None = None

    def _build(self) -> None:
        param, settings = self.parameter_values, self.settings
        n = settings.horizon
        n_series = param["Number of cells in series"]
        n_parallel = param["Number of cells in parallel"]
        model = TheveninModel(param)
        step = model.fast_step_function(settings.dt)
        output = model.output_function()

        # Temperature is scaled by 100 and SOC-like states by 1 for conditioning.
        self._x_scale = np.array([1.0, 0.1, 0.1, 100.0])
        self._u_scale = param["Cell capacity [A.h]"]
        power_scale = self._u_scale * n_parallel * param.nominal_pack_voltage

        x_bar = [ca.MX.sym("x_low", 4, n + 1), ca.MX.sym("x_high", 4, n + 1)]
        u_bar = ca.MX.sym("u", 1, n)
        slack = ca.MX.sym("s", 3, n)
        x_0 = [ca.MX.sym("x0_low", 4), ca.MX.sym("x0_high", 4)]
        p_cell = [ca.MX.sym("p_low", 4), ca.MX.sym("p_high", 4)]
        reference = ca.MX.sym("P_ref", 1, n)
        u_previous = ca.MX.sym("u_previous")
        limits = ca.MX.sym("limits", 5)
        v_min, v_max, soc_min, soc_max, temperature_max = ca.vertsplit(limits)

        x = [ca.diag(self._x_scale) @ v for v in x_bar]
        u = self._u_scale * u_bar
        equalities, inequalities, voltages = [], [], []
        for x_i, x0_i, p_i in zip(x, x_0, p_cell, strict=True):
            scale = ca.diag(1 / self._x_scale)
            equalities.append(scale @ (x_i[:, 0] - x0_i))
            x_next = step.map(n)(x_i[:, :-1], u, ca.repmat(p_i, 1, n))
            equalities.append(ca.vec(scale @ (x_i[:, 1:] - x_next)))
            v_i = output.map(n)(x_i[:, 1:], u, ca.repmat(p_i, 1, n))
            voltages.append(v_i)
            # One slack unit is 10 mV, 1% SOC or 1 K.
            inequalities += [
                ca.vec((v_min - v_i) / 0.01 - slack[0, :]),
                ca.vec((v_i - v_max) / 0.01 - slack[0, :]),
                ca.vec((soc_min - x_i[0, 1:]) / 0.01 - slack[1, :]),
                ca.vec((x_i[0, 1:] - soc_max) / 0.01 - slack[1, :]),
                ca.vec(x_i[3, 1:] - temperature_max - slack[2, :]),
            ]

        power = u * n_parallel * n_series * (voltages[0] + voltages[1]) / 2
        rate = ca.horzcat(u_bar[0] - u_previous / self._u_scale, ca.diff(u_bar, 1, 1))
        cost = (
            settings.tracking_weight * ca.sumsqr((power - reference) / power_scale)
            + settings.rate_weight * ca.sumsqr(rate)
            + settings.slack_weight * (ca.sum1(ca.vec(slack)) + ca.sumsqr(slack))
        )

        decision = ca.veccat(*x_bar, u_bar, slack)
        parameters = ca.veccat(*x_0, *p_cell, reference, u_previous, limits)
        equality = ca.vertcat(*equalities)
        inequality = ca.vertcat(*inequalities)
        self._solver = ca.nlpsol(
            "mpc",
            settings.solver,
            {
                "x": decision,
                "p": parameters,
                "f": cost,
                "g": ca.vertcat(equality, inequality),
            },
            {"print_time": False, "error_on_fail": False}
            | SOLVER_OPTIONS[settings.solver],
        )
        self._unpack = ca.Function(
            "unpack",
            [decision, parameters],
            [*x, u, slack, *voltages],
        )

        n_x = 8 * (n + 1)
        self._lbx = np.full(decision.numel(), -np.inf)
        self._ubx = np.full(decision.numel(), np.inf)
        charge = param["Maximum cell charge current [A]"] / self._u_scale
        discharge = param["Maximum cell discharge current [A]"] / self._u_scale
        self._lbx[n_x : n_x + n] = -charge
        self._ubx[n_x : n_x + n] = discharge
        self._lbx[n_x + n :] = 0.0
        self._lbg = np.concatenate(
            [np.zeros(equality.numel()), np.full(inequality.numel(), -np.inf)]
        )
        self._ubg = np.zeros(self._lbg.size)

    def reset(self) -> None:
        """Forget the previous solution that is used as initial guess."""
        self._guess = None

    def _cold_start(self, x_low, x_high) -> dict[str, np.ndarray]:
        n = self.settings.horizon
        columns = [np.tile(x / self._x_scale, n + 1) for x in (x_low, x_high)]
        return {"x0": np.concatenate([*columns, np.zeros(4 * n)])}

    def _shift(self, solution: dict) -> dict[str, np.ndarray]:
        n = self.settings.horizon
        decision = solution["x"].full().ravel()
        blocks = np.split(decision, np.cumsum([4 * (n + 1), 4 * (n + 1), n]))
        shifted = [
            np.concatenate([block[width:], block[-width:]])
            for block, width in zip(blocks, (4, 4, 1, 3), strict=True)
        ]
        return {
            "x0": np.concatenate(shifted),
            "lam_x0": solution["lam_x"].full().ravel(),
            "lam_g0": solution["lam_g"].full().ravel(),
        }

    def solve(
        self,
        states: tuple[np.ndarray, np.ndarray],
        resistance_scale: tuple[float, float],
        ambient_temperature: float,
        requested_power: np.ndarray,
        previous_current: float,
        limits: OperatingLimits,
    ) -> MPCSolution:
        """
        Solve the optimal control problem once.

        Parameters
        ----------
        states : tuple of numpy.ndarray
            Model states of the lowest and highest cell.
        resistance_scale : tuple of float
            Resistance scale of the lowest and highest cell.
        ambient_temperature : float
            Ambient temperature [K].
        requested_power : numpy.ndarray
            Requested pack power over the horizon [W], positive on discharge.
        previous_current : float
            Pack current applied in the previous step [A].
        limits : OperatingLimits
            Operating limits.

        Returns
        -------
        MPCSolution
            Planned current, predictions and solver statistics.
        """
        param = self.parameter_values
        n_parallel = param["Number of cells in parallel"]
        x_low, x_high = (np.asarray(x, dtype=float) for x in states)
        cells = [[ambient_temperature, 1.0, r, 1.0] for r in resistance_scale]
        parameters = np.concatenate(
            [
                x_low,
                x_high,
                *cells,
                requested_power,
                [previous_current / n_parallel],
                [
                    param["Lower voltage cut-off [V]"] + limits.voltage_margin,
                    param["Upper voltage cut-off [V]"] - limits.voltage_margin,
                    limits.soc_min,
                    limits.soc_max,
                    limits.temperature_max,
                ],
            ]
        )
        guess = self._guess or self._cold_start(x_low, x_high)

        start = time.perf_counter()
        solution = self._solver(
            p=parameters,
            lbx=self._lbx,
            ubx=self._ubx,
            lbg=self._lbg,
            ubg=self._ubg,
            **guess,
        )
        solve_time = time.perf_counter() - start

        statistics = self._solver.stats()
        success = bool(statistics["success"])
        if success:
            self._guess = self._shift(solution)
        else:
            logger.warning("MPC solver failed: %s", statistics["return_status"])
            self._guess = None
        unpacked = self._unpack(solution["x"], parameters)
        x_low, x_high, u, slack, v_low, v_high = (v.full() for v in unpacked)
        return MPCSolution(
            success=success,
            status=str(statistics["return_status"]),
            iterations=int(statistics["iter_count"]),
            solve_time=solve_time,
            cost=float(solution["f"]),
            max_slack=float(slack.max()),
            current=u[0] * n_parallel,
            states_low=x_low,
            states_high=x_high,
            voltage_low=v_low[0],
            voltage_high=v_high[0],
        )
