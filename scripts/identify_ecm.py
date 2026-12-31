"""
Identify a 2RC Thevenin model from virtual pulse tests on the PyBaMM DFN model.

The test cell is the LG M50 parameter set "Chen2020", or the 2.3 A.h LFP cell of the set
"Prada2013" with ``--cell lfp``. For each state of charge the
script applies one discharge pulse, lets the cell relax, and fits R0, R1, C1, R2 and
C2 to the simulated voltage. PyBaMM is needed only for this script.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pybamm
from scipy.optimize import least_squares

logger = logging.getLogger(__name__)

PULSE_DURATION = 180.0
REST_DURATION = 900.0
SOC_GRID = np.array(
    [0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
)


CELLS = {"lgm50": "Chen2020", "lfp": "Prada2013"}
# Order R0, R1, tau1, R2, tau2. The flat LFP curve leaves the slow pair undetermined,
# so the time constants are kept within the length of the test.
LFP_BOUNDS = np.log([[1e-3, 1e-4, 1.0, 1e-4, 60.0], [0.5, 0.5, 60.0, 0.5, 900.0]])


def overpotential(theta: np.ndarray, time: np.ndarray, current: float) -> np.ndarray:
    """Return the 2RC overpotential [V] for a pulse followed by a rest."""
    r0, r1, tau1, r2, tau2 = np.exp(theta)
    result = np.where(time <= PULSE_DURATION, r0 * current, 0.0)
    for resistance, tau in ((r1, tau1), (r2, tau2)):
        rise = 1 - np.exp(-np.minimum(time, PULSE_DURATION) / tau)
        decay = np.exp(-np.maximum(time - PULSE_DURATION, 0) / tau)
        result = result + resistance * current * rise * decay
    return result


def identify(
    c_rate: float, parameter_set: str = "Chen2020"
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """
    Run the virtual tests and fit the model.

    Parameters
    ----------
    c_rate : float
        Amplitude of the discharge pulse as a C-rate.
    parameter_set : str, optional
        Name of the PyBaMM parameter set.

    Returns
    -------
    tuple
        Open-circuit voltage table, RC parameter table and capacity [A.h].
    """
    is_lfp = parameter_set == CELLS["lfp"]
    values = pybamm.ParameterValues(parameter_set)
    param = pybamm.LithiumIonParameters()
    solver = pybamm.lithium_ion.ElectrodeSOHSolver(values)
    x_0, x_100, y_100, y_0 = (float(v) for v in solver.get_min_max_stoichiometries())
    capacity = float(values.evaluate(param.n.Q_init)) * (x_100 - x_0)

    def ocv(soc):
        x = x_0 + soc * (x_100 - x_0)
        y = y_0 - soc * (y_0 - y_100)
        u_p = values["Positive electrode OCP [V]"](pybamm.Array(y))
        u_n = values["Negative electrode OCP [V]"](pybamm.Array(x))
        return (u_p - u_n).evaluate().ravel()

    # The grid is finer near empty, where the graphite potential rises steeply.
    soc_ocv = np.concatenate(
        [np.linspace(0, 0.1, 11), np.linspace(0.125, 0.95, 34), [0.975, 1.0]]
    )
    if is_lfp:
        soc_ocv = np.union1d(soc_ocv.round(4), np.linspace(0.95, 1, 11).round(4))
    ocv_table = pd.DataFrame({"SOC": soc_ocv, "Open-circuit voltage [V]": ocv(soc_ocv)})

    current = c_rate * values["Nominal cell capacity [A.h]"]
    experiment = pybamm.Experiment(
        [
            (
                f"Discharge at {current} A for {PULSE_DURATION} s",
                f"Rest for {REST_DURATION} s",
            )
        ],
        period="2 s",
    )
    rows = []
    bounds = LFP_BOUNDS if is_lfp else (-np.inf, np.inf)
    theta = np.log([0.02, 0.01, 10.0, 0.01, 150.0])
    for soc in SOC_GRID[::-1]:
        simulation = pybamm.Simulation(
            pybamm.lithium_ion.DFN(), parameter_values=values, experiment=experiment
        )
        solution = simulation.solve(initial_soc=soc)
        time = solution["Time [s]"].entries
        voltage = solution["Voltage [V]"].entries
        applied = solution["Current [A]"].entries
        charge = solution["Discharge capacity [A.h]"].entries
        measured = ocv(soc - (charge - charge[0]) / capacity) - voltage
        # Drop the switching instants, where the reported current is ambiguous.
        keep = (time > 0) & (np.abs(time - PULSE_DURATION) > 0.5)
        keep &= (np.abs(applied - current) < 1e-3) == (time <= PULSE_DURATION)
        fit = least_squares(
            lambda th, t=time[keep], m=measured[keep]: (
                overpotential(th, t, current) - m
            ),
            theta,
            x_scale="jac",
            bounds=bounds,
        )
        theta = fit.x
        r0, r1, tau1, r2, tau2 = np.exp(theta)
        rows.append(
            {
                "SOC": soc,
                "Ohmic resistance [Ohm]": r0,
                "RC1 resistance [Ohm]": r1,
                "RC1 capacitance [F]": tau1 / r1,
                "RC2 resistance [Ohm]": r2,
                "RC2 capacitance [F]": tau2 / r2,
                "Fit RMSE [mV]": 1e3 * np.sqrt(np.mean(fit.fun**2)),
            }
        )
        logger.info("SOC %.2f: %s", soc, rows[-1])
    return ocv_table, pd.DataFrame(rows[::-1]), capacity


def main() -> None:
    default = Path(__file__).parents[1] / "src" / "bms_mpc_dashboard" / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c-rate", type=float, default=0.5)
    parser.add_argument("--cell", choices=list(CELLS), default="lgm50")
    parser.add_argument("--output", type=Path, default=default)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    ocv_table, rc_table, capacity = identify(args.c_rate, CELLS[args.cell])
    ocv_table.to_csv(
        args.output / f"ocv_{args.cell}.csv", index=False, float_format="%.8g"
    )
    rc_table.to_csv(
        args.output / f"rc_{args.cell}.csv", index=False, float_format="%.8g"
    )
    logger.info("Capacity between voltage limits: %.5f A.h", capacity)


if __name__ == "__main__":
    main()
