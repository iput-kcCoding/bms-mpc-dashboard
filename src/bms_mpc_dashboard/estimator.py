"""Extended Kalman filter for the state of charge and resistance of each cell."""

from __future__ import annotations

import casadi as ca
import numpy as np

from bms_mpc_dashboard.model import TheveninModel
from bms_mpc_dashboard.parameters import ParameterValues

# Order: SOC, RC1 voltage, RC2 voltage, temperature, resistance scale.
PROCESS_NOISE = np.array([2e-6, 1e-4, 5e-5, 5e-3, 5e-4])
INITIAL_DEVIATION = np.array([0.1, 1e-3, 1e-3, 0.5, 0.15])
TEMPERATURE_DEVIATION = 0.2


class CellEKF:
    """
    Independent EKF for every series cell group.

    The state is the model state plus a resistance scale, modelled as a random walk.
    Jacobians come from automatic differentiation of the symbolic model.

    Parameters
    ----------
    parameter_values : ParameterValues
        Cell and pack parameters.
    initial_soc : numpy.ndarray
        Initial guess of the state of charge of each cell group.
    initial_temperatures : numpy.ndarray
        Initial temperature of each cell group [K].
    ambient_temperature : float
        Ambient temperature [K].
    dt : float
        Sampling time [s].
    initial_soc_deviation : numpy.ndarray, optional
        Standard deviation of the initial guess of each cell group.
    """

    def __init__(
        self,
        parameter_values: ParameterValues,
        initial_soc: np.ndarray,
        initial_temperatures: np.ndarray,
        ambient_temperature: float,
        dt: float = 1.0,
        initial_soc_deviation: np.ndarray | None = None,
    ):
        self.n_series = parameter_values["Number of cells in series"]
        self.n_parallel = parameter_values["Number of cells in parallel"]
        self.ambient_temperature = ambient_temperature
        self._update = self._build(
            TheveninModel(parameter_values),
            dt,
            parameter_values["Estimator voltage deviation [V]"],
        ).map(self.n_series)

        self.mean = np.zeros((5, self.n_series))
        self.mean[0] = initial_soc
        self.mean[3] = initial_temperatures
        self.mean[4] = 1.0
        self._covariance = np.tile(np.diag(INITIAL_DEVIATION**2), self.n_series)
        if initial_soc_deviation is not None:
            self._covariance[0, ::5] = initial_soc_deviation**2

    @staticmethod
    def _build(
        model: TheveninModel, dt: float, voltage_deviation: float
    ) -> ca.Function:
        z = ca.MX.sym("z", model.n_states + 1)
        covariance = ca.MX.sym("P", z.numel(), z.numel())
        u = ca.MX.sym("u")
        ambient_temperature = ca.MX.sym("T_amb")
        y = ca.MX.sym("y", 2)

        def split(state):
            p = ca.vertcat(ambient_temperature, 1, state[4], 1)
            return state[:4], u, p

        z_next = ca.vertcat(model.step_function(dt)(*split(z)), z[4])
        predict = ca.Function(
            "predict", [z, u, ambient_temperature], [z_next, ca.jacobian(z_next, z)]
        )
        output = ca.vertcat(model.output_function()(*split(z)), z[3])
        observe = ca.Function(
            "observe", [z, u, ambient_temperature], [output, ca.jacobian(output, z)]
        )

        z_prior, f_z = predict(z, u, ambient_temperature)
        p_prior = f_z @ covariance @ f_z.T + ca.diag(PROCESS_NOISE**2 * dt)
        y_prior, h_z = observe(z_prior, u, ambient_temperature)
        noise = ca.diag([voltage_deviation**2, TEMPERATURE_DEVIATION**2])
        innovation = y - y_prior
        gain = ca.solve(h_z @ p_prior @ h_z.T + noise, h_z @ p_prior).T
        z_post = z_prior + gain @ innovation
        # The Joseph form keeps the covariance symmetric and positive.
        factor = ca.DM.eye(z.numel()) - gain @ h_z
        p_post = factor @ p_prior @ factor.T + gain @ noise @ gain.T
        z_post[0] = ca.fmin(ca.fmax(z_post[0], 0), 1)
        return ca.Function(
            "ekf",
            [z, covariance, u, ambient_temperature, y],
            [z_post, p_post, innovation],
        )

    @property
    def soc(self) -> np.ndarray:
        """Estimated state of charge of each cell group."""
        return self.mean[0].copy()

    @property
    def soc_deviation(self) -> np.ndarray:
        """Standard deviation of the SOC estimate of each cell group."""
        return np.sqrt(self._covariance[0, ::5])

    @property
    def model_states(self) -> np.ndarray:
        """Estimated states of the cell model, one column per cell group."""
        return self.mean[:4].copy()

    @property
    def resistance_scale(self) -> np.ndarray:
        """Estimated resistance relative to the parameter table."""
        return self.mean[4].copy()

    def update(
        self,
        pack_current: float | np.ndarray,
        cell_voltages: np.ndarray,
        cell_temperatures: np.ndarray,
    ) -> np.ndarray:
        """
        Run one prediction and correction.

        Parameters
        ----------
        pack_current : float or numpy.ndarray
            Mean current through each cell group since the previous update [A].
        cell_voltages : numpy.ndarray
            Measured voltages [V].
        cell_temperatures : numpy.ndarray
            Measured temperatures [K].

        Returns
        -------
        numpy.ndarray
            Voltage innovation of each cell group [V].
        """
        current = np.full((1, self.n_series), pack_current) / self.n_parallel
        ambient = np.full((1, self.n_series), self.ambient_temperature)
        outputs = np.vstack([cell_voltages, cell_temperatures])
        mean, covariance, innovation = self._update(
            self.mean, self._covariance, current, ambient, outputs
        )
        self.mean = mean.full()
        self._covariance = covariance.full()
        return innovation.full()[0]
