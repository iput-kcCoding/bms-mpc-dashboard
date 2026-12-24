"""
Numerical checks of the model, the estimator and the MPC.

Each check can be run alone, for example ``python scripts/validate.py model``. The
"model" check compares the 2RC model with the PyBaMM DFN and needs PyBaMM.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor

import casadi as ca
import numpy as np

from bms_mpc_dashboard.controller import MPCSettings, PowerTrackingMPC
from bms_mpc_dashboard.engine import ControlLoop
from bms_mpc_dashboard.limits import OperatingLimits
from bms_mpc_dashboard.model import TheveninModel
from bms_mpc_dashboard.parameters import KELVIN, ParameterValues
from bms_mpc_dashboard.plant import PackPlant
from bms_mpc_dashboard.scenarios import SCENARIOS
from bms_mpc_dashboard.sources import SimulatedSource


def run_loop(
    name: str,
    settings: MPCSettings | None = None,
    duration: float | None = None,
    **limits,
) -> ControlLoop:
    """Run a scenario in closed loop and return the loop with its records."""
    param = ParameterValues.lgm50_pack()
    scenario = SCENARIOS[name]
    ambient = scenario.ambient_temperature_degC + KELVIN
    plant = PackPlant(param, scenario.initial_soc, ambient)
    loop = ControlLoop(
        param,
        SimulatedSource(plant, scenario.request),
        np.full(plant.n_series, scenario.initial_soc - 0.08),
        ambient,
        settings,
        OperatingLimits(**limits),
    )
    while loop.time < (duration or scenario.duration):
        loop.step()
    return loop


def run_all(function: Callable, names: Iterable[str], jobs: int) -> None:
    """Call a function for every name, in parallel if ``jobs`` is above one."""
    with ProcessPoolExecutor(jobs) as executor:
        list(executor.map(function, names))


def summarise(label: str, loop: ControlLoop) -> None:
    """Print the main figures of a closed-loop run."""
    data = loop.to_dataframe()
    voltages = data.filter(regex=r"voltage \[V\]").filter(like="Cell")
    temperature = data.filter(like="temperature").to_numpy().max()
    error = 100 * (
        data.filter(like="SOC estimate").to_numpy()
        - data.filter(like="true SOC").to_numpy()
    )
    settled = error[data["Time [s]"] > 600]
    solve_time = 1e3 * data["Solve time [s]"]
    interval = loop.settings.dt / 3.6e6
    print(
        f"{label}: V {voltages.to_numpy().min():.3f} to "
        f"{voltages.to_numpy().max():.3f} V, Tmax {temperature:.1f} degC, "
        f"energy {data['Power [W]'].sum() * interval:.3f} of "
        f"{data['Requested power [W]'].sum() * interval:.3f} kWh, "
        f"SOC RMSE {np.sqrt(np.mean(settled**2)):.2f}% max {abs(settled).max():.2f}%, "
        f"solve {solve_time.mean():.0f}/{solve_time.quantile(0.99):.0f}/"
        f"{solve_time.max():.0f} ms (mean/p99/max), iterations "
        f"{data['Solver iterations'].mean():.1f}/{data['Solver iterations'].max()}, "
        f"failed {(~data['Solver success']).sum()} of {len(data)}"
    )


def compare_with_dfn(name: str) -> None:
    """Compare the 2RC model with the DFN on the current of one scenario."""
    import pybamm

    param = ParameterValues.lgm50_pack()
    model = TheveninModel(param)
    step, output = model.fast_step_function(10.0), model.output_function()
    data = run_loop(name).to_dataframe()
    current = data["MPC current [A]"].to_numpy() / 20
    soc = SCENARIOS[name].initial_soc
    time = 10.0 * np.arange(len(current) + 1)
    # Isothermal at 25 degC, because Chen2020 has no temperature dependence.
    edges = np.column_stack([time[:-1] + 0.05, time[1:]]).ravel()
    profile = np.column_stack([edges, np.repeat(current, 2)])
    profile[0, 0] = 0.0
    values = pybamm.ParameterValues("Chen2020")
    values["Current function [A]"] = pybamm.Interpolant(
        profile[:, 0], profile[:, 1], pybamm.t
    )
    simulation = pybamm.Simulation(pybamm.lithium_ion.DFN(), parameter_values=values)
    solution = simulation.solve(profile[:, 0], initial_soc=soc)
    # The colder DFN may reach a voltage cut-off before the end of the scenario.
    times = time[1:][time[1:] <= solution["Time [s]"].entries[-1]]
    reference = solution["Voltage [V]"](times)
    x, voltage = np.array([soc, 0, 0, 298.15]), []
    for u in current[: len(reference)]:
        x = step(x, u, [298.15, 1, 1, 1e4]).full().ravel()
        voltage.append(float(output(x, u, [298.15, 1, 1, 1])))
    error = 1e3 * (np.array(voltage) - reference)
    print(
        f"2RC model against DFN, {name}: RMSE {np.sqrt(np.mean(error**2)):.1f} mV, "
        f"max {abs(error).max():.1f} mV over {len(error)} of {len(current)} samples"
    )


def check_model(jobs: int) -> None:
    """Compare the 2RC model with the DFN for every scenario."""
    run_all(compare_with_dfn, SCENARIOS, jobs)


def check_solver(jobs: int) -> None:
    """Solve the same problems from scratch with IPOPT and with an SQP method."""
    param = ParameterValues.lgm50_pack()
    solvers = {
        name: PowerTrackingMPC(param, MPCSettings(solver=name))
        for name in ("ipopt", "sqpmethod")
    }
    rng = np.random.default_rng(1)
    cost_errors, current_errors, failures = [], [], 0
    for _ in range(12):
        soc = rng.uniform(0.15, 0.85)
        temperature = rng.uniform(300, 317)
        low = np.array([soc - 0.01, 0, 0, temperature])
        high = np.array([soc + 0.01, 0, 0, temperature])
        power = np.full(30, rng.uniform(-6000, 7000))
        results = []
        for solver in solvers.values():
            solver.reset()
            args = ((low, high), (1.0, 1.1), 305.0, power, 0.0, OperatingLimits())
            results.append(solver.solve(*args))
        if not all(result.success for result in results):
            failures += 1
            continue
        cost_errors.append(abs(results[0].cost - results[1].cost))
        current_errors.append(abs(results[0].current - results[1].current).max())
    print(
        f"IPOPT against SQP: {len(cost_errors)} problems solved by both, "
        f"{failures} not solved by one of them, largest difference in cost "
        f"{max(cost_errors):.1e} and in pack current {max(current_errors):.1e} A"
    )


def check_balance(jobs: int) -> None:
    """Check charge and heat balance of one simulated cell."""
    model = TheveninModel(ParameterValues.lgm50_pack())
    step = model.step_function(1.0)
    param = model.parameter_values
    x, p = np.array([0.9, 0, 0, 305.0]), [305.0, 1, 1, 1]
    heat = ca.Function(
        "heat",
        [model.states, model.input, model.parameters],
        [model.variables["Heating [W]"] - model.variables["Cooling [W]"]],
    )
    charge = energy = 0.0
    for k in range(3600):
        u = 5.0 if (k // 300) % 2 == 0 else -2.0
        x_next = step(x, u, p).full().ravel()
        energy += float(heat(x, u, p) + heat(x_next, u, p)) / 2
        charge += u / 3600
        x = x_next
    stored = (
        param["Cell mass [kg]"]
        * param["Cell specific heat capacity [J.kg-1.K-1]"]
        * (x[3] - 305.0)
    )
    print(
        f"Charge balance error {abs((0.9 - x[0]) * 5.1532 - charge):.1e} A.h, "
        f"heat balance error {abs(stored - energy):.1e} J of {stored:.1f} J"
    )


def run_scenario(name: str) -> None:
    """Run one scenario with the default settings."""
    summarise(name, run_loop(name))


def check_scenarios(jobs: int) -> None:
    """Run every scenario with the default settings."""
    run_all(run_scenario, SCENARIOS, jobs)


SENSITIVITY_CASES = {
    "N=30, Ts=10 s, rate weight 0.1": {},
    "N=15, Ts=10 s": {"horizon": 15},
    "N=60, Ts=10 s": {"horizon": 60},
    "N=60, Ts=5 s": {"horizon": 60, "dt": 5.0},
    "N=15, Ts=20 s": {"horizon": 15, "dt": 20.0},
    "rate weight 1": {"rate_weight": 1.0},
}


def run_sensitivity_case(label: str) -> None:
    """Run the start of the boat trip with a 34 degC limit, which is then active."""
    settings = MPCSettings(**SENSITIVITY_CASES[label])
    loop = run_loop("boat_trip", settings, 2400.0, temperature_max=34 + KELVIN)
    summarise(label, loop)


def check_sensitivity(jobs: int) -> None:
    """Vary horizon, sample time and rate weight."""
    run_all(run_sensitivity_case, SENSITIVITY_CASES, jobs)


CHECKS = {
    "model": check_model,
    "solver": check_solver,
    "balance": check_balance,
    "scenarios": check_scenarios,
    "sensitivity": check_sensitivity,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", nargs="*", default=list(CHECKS), metavar="check")
    parser.add_argument(
        "--jobs", type=int, default=1, help="use 1 for undisturbed solve times"
    )
    args = parser.parse_args()
    for name in args.checks:
        CHECKS[name](args.jobs)


if __name__ == "__main__":
    main()
