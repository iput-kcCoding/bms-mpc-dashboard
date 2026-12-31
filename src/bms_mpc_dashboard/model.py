"""Symbolic equivalent-circuit model shared by the plant, the estimator and the MPC."""

from __future__ import annotations

import casadi as ca
import numpy as np
from scipy.interpolate import PchipInterpolator

from bms_mpc_dashboard.parameters import ParameterValues

GAS_CONSTANT = 8.314462618


class TheveninModel:
    """
    Two-RC Thevenin cell model with a lumped thermal balance.

    Current is positive on discharge, as in PyBaMM. The equations are CasADi
    expressions, so discretised steps and exact Jacobians follow from one definition.

    Parameters
    ----------
    parameter_values : ParameterValues
        Cell parameters.

    Attributes
    ----------
    rhs : dict
        Time derivative of each state, by state name.
    initial_conditions : dict
        Default initial value of each state, by state name.
    variables : dict
        Output expressions by name.
    events : dict
        Expressions that are positive inside the operating window.
    """

    def __init__(self, parameter_values: ParameterValues):
        self.parameter_values = param = parameter_values

        soc = ca.MX.sym("soc")
        v_rc1 = ca.MX.sym("v_rc1")
        v_rc2 = ca.MX.sym("v_rc2")
        temperature = ca.MX.sym("T")
        current = ca.MX.sym("I")
        ambient_temperature = ca.MX.sym("T_amb")
        capacity_scale = ca.MX.sym("capacity_scale")
        resistance_scale = ca.MX.sym("resistance_scale")
        cooling_scale = ca.MX.sym("cooling_scale")

        # The tables are only defined on [0, 1]; a spline must not be extrapolated.
        soc_table = ca.fmin(ca.fmax(soc, 0), 1)
        arrhenius = ca.exp(
            param["Resistance activation energy [J.mol-1]"]
            / GAS_CONSTANT
            * (1 / temperature - 1 / param["Reference temperature [K]"])
        )
        factor = resistance_scale * arrhenius
        coefficient_values = ca.vertcat(
            self._rc_spline("Ohmic resistance [Ohm]")(soc_table) * factor,
            self._rc_spline("RC1 resistance [Ohm]")(soc_table) * factor,
            self._rc_spline("RC2 resistance [Ohm]")(soc_table) * factor,
            self._rc_spline("RC1 capacitance [F]")(soc_table),
            self._rc_spline("RC2 capacitance [F]")(soc_table),
        )
        r_0, r_1, r_2, c_1, c_2 = ca.vertsplit(coefficient_values)
        ocv = self._ocv_spline()(soc_table)

        voltage = ocv - r_0 * current - v_rc1 - v_rc2
        # Reversible (entropic) heat is neglected.
        heating = r_0 * current**2 + v_rc1**2 / r_1 + v_rc2**2 / r_2
        cooling = (
            cooling_scale
            * param["Cell cooling conductance [W.K-1]"]
            * (temperature - ambient_temperature)
        )
        heat_capacity = (
            param["Cell mass [kg]"] * param["Cell specific heat capacity [J.kg-1.K-1]"]
        )
        capacity = 3600 * param["Cell capacity [A.h]"] * capacity_scale

        self.rhs = {
            "SOC": -current / capacity,
            "RC1 voltage [V]": current / c_1 - v_rc1 / (r_1 * c_1),
            "RC2 voltage [V]": current / c_2 - v_rc2 / (r_2 * c_2),
            "Temperature [K]": (heating - cooling) / heat_capacity,
        }
        self.initial_conditions = {
            "SOC": 0.5,
            "RC1 voltage [V]": 0.0,
            "RC2 voltage [V]": 0.0,
            "Temperature [K]": param["Reference temperature [K]"],
        }
        self.variables = {
            "Voltage [V]": voltage,
            "Open-circuit voltage [V]": ocv,
            "Heating [W]": heating,
            "Cooling [W]": cooling,
        }
        self.events = {
            "Minimum voltage [V]": voltage - param["Lower voltage cut-off [V]"],
            "Maximum voltage [V]": param["Upper voltage cut-off [V]"] - voltage,
        }

        self.states = ca.vertcat(soc, v_rc1, v_rc2, temperature)
        self.input = current
        self.parameters = ca.vertcat(
            ambient_temperature, capacity_scale, resistance_scale, cooling_scale
        )
        self.coefficients = ca.Function(
            "coefficients",
            [self.states, self.parameters],
            [coefficient_values],
            ["x", "p"],
            ["coefficients"],
        )
        self.n_states = self.states.numel()
        self.n_parameters = self.parameters.numel()

    def _ocv_spline(self) -> ca.Function:
        table = self.parameter_values["OCV table"]
        soc = table["SOC"].to_numpy()
        voltage = table["Open-circuit voltage [V]"].to_numpy()
        spline = ca.interpolant("ocv", "bspline", [soc], voltage)
        grid = np.linspace(0, 1, 201)
        if np.any(np.diff(spline(grid).full().ravel()) < 0):
            # The steep ends of an LFP curve make a cubic spline overshoot.
            resampled = PchipInterpolator(soc, voltage)(grid)
            spline = ca.interpolant("ocv", "bspline", [grid], resampled)
        return spline

    def _rc_spline(self, name: str) -> ca.Function:
        # Resampling a monotone interpolant keeps the smooth spline from overshooting.
        table = self.parameter_values["RC table"]
        soc = table["SOC"].to_numpy()
        grid = np.linspace(0, 1, 41)
        values = PchipInterpolator(soc, np.log(table[name].to_numpy()))(
            np.clip(grid, soc[0], soc[-1])
        )
        return ca.interpolant("rc", "bspline", [grid], np.exp(values))

    def output_function(self) -> ca.Function:
        """Return ``(x, u, p) -> voltage``."""
        return ca.Function(
            "output",
            [self.states, self.input, self.parameters],
            [self.variables["Voltage [V]"]],
            ["x", "u", "p"],
            ["voltage"],
        )

    def step_function(self, dt: float, substeps: int = 1) -> ca.Function:
        """
        Discretise the model with the classical fourth-order Runge-Kutta method.

        Parameters
        ----------
        dt : float
            Step size [s].
        substeps : int, optional
            Number of Runge-Kutta steps inside ``dt``.

        Returns
        -------
        casadi.Function
            Map ``(x, u, p) -> x_next`` with the current held constant.
        """
        arguments = [self.states, self.input, self.parameters]
        rhs = ca.Function("rhs", arguments, [ca.vertcat(*self.rhs.values())])
        h = dt / substeps
        x, u, p = arguments
        for _ in range(substeps):
            k_1 = rhs(x, u, p)
            k_2 = rhs(x + h / 2 * k_1, u, p)
            k_3 = rhs(x + h / 2 * k_2, u, p)
            k_4 = rhs(x + h * k_3, u, p)
            x = x + h / 6 * (k_1 + 2 * k_2 + 2 * k_3 + k_4)
        return ca.Function("step", arguments, [x], ["x", "u", "p"], ["x_next"])

    def fast_step_function(self, dt: float) -> ca.Function:
        """
        Discretise the model with table values frozen over the step.

        The RC pairs are then linear and solved exactly, and the thermal balance uses
        the mean RC voltage. This needs one table lookup instead of four per step,
        which matters inside the MPC.

        Parameters
        ----------
        dt : float
            Step size [s].

        Returns
        -------
        casadi.Function
            Map ``(x, u, p) -> x_next`` with the current held constant.
        """
        x = ca.MX.sym("x", self.n_states)
        u = ca.MX.sym("u")
        p = ca.MX.sym("p", self.n_parameters)
        param = self.parameter_values
        r_0, r_1, r_2, c_1, c_2 = ca.vertsplit(self.coefficients(x, p))
        ambient_temperature, capacity_scale, _, cooling_scale = ca.vertsplit(p)

        next_rc, heating = [], r_0 * u**2
        for v_rc, r, c in ((x[1], r_1, c_1), (x[2], r_2, c_2)):
            v_next = r * u + (v_rc - r * u) * ca.exp(-dt / (r * c))
            heating += ((v_rc + v_next) / 2) ** 2 / r
            next_rc.append(v_next)
        conductance = cooling_scale * param["Cell cooling conductance [W.K-1]"]
        heat_capacity = (
            param["Cell mass [kg]"] * param["Cell specific heat capacity [J.kg-1.K-1]"]
        )
        equilibrium = ambient_temperature + heating / conductance
        x_next = ca.vertcat(
            x[0] - u * dt / (3600 * param["Cell capacity [A.h]"] * capacity_scale),
            *next_rc,
            equilibrium
            + (x[3] - equilibrium) * ca.exp(-conductance * dt / heat_capacity),
        )
        return ca.Function(
            "fast_step", [x, u, p], [x_next], ["x", "u", "p"], ["x_next"]
        )
