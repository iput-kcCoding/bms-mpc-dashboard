"""
Draw the data figures of the manual from the installed package.

Run ``python tools/make_figures.py`` in the manual folder. The simulated scenarios are
stored in ``tools/data`` and are only simulated again when a file is missing.
"""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bms_mpc_dashboard.can_protocol import encode_scan
from bms_mpc_dashboard.engine import ControlLoop
from bms_mpc_dashboard.live import CANSettings, CANSource
from bms_mpc_dashboard.parameters import ParameterValues
from bms_mpc_dashboard.scenarios import SCENARIOS
from bms_mpc_dashboard.session import DashboardSession, SessionConfig
from bms_mpc_dashboard.sources import initial_soc_deviation, initial_soc_from_voltage
from bms_mpc_dashboard.virtual_device import VirtualDevice

ROOT = Path(__file__).parents[1]
DATA = ROOT / "tools" / "data"
FIGURES = ROOT / "figures"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00a888", "#666666"
WIDTH = 6.3
LIVE_SOC = (30, 60, 80, 90)
LIVE_SEEDS = range(4)
LIVE_MINUTES = 25

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999999",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e7e7e7",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "pdf.fonttype": 42,
    }
)


def simulate(name: str) -> None:
    """Run one scenario of the dashboard and store its log."""
    ambient = SCENARIOS[name].ambient_temperature_degC
    session = DashboardSession(SessionConfig(scenario=name, ambient_degC=ambient))
    while session.loop.time < SCENARIOS[name].duration:
        session.loop.step()
    session.to_dataframe().to_csv(DATA / f"{name}.csv", index=False)


def simulate_live(soc: int, seed: int) -> None:
    """Store the SOC of the LFP pack as seen through the CAN protocol, in percent."""
    param = ParameterValues.lfp_pack()
    settings = CANSettings("virtual", f"manual-{soc}-{seed}")
    device = VirtualDevice(settings, param, initial_soc=soc / 100, seed=seed)
    source = CANSource(settings)

    def feed(duration: float) -> None:
        # Bypass the bus, so that the run is faster than real time.
        for _ in range(round(duration / device.plant.dt)):
            for offset, data in encode_scan(device.next_scan()):
                source.process(offset, data)

    feed(device.plant.dt)
    first = source.read()
    guess = initial_soc_from_voltage(param, first)
    deviation = initial_soc_deviation(param, guess)
    loop = ControlLoop(param, source, guess, 305.15, initial_soc_deviation=deviation)
    rows = [(0.0, *guess, *deviation, *device.plant.soc, True)]
    for _ in range(LIVE_MINUTES * 6):
        feed(loop.settings.dt)
        record = loop.step()
        rows.append(
            (
                record["Time [s]"],
                *record["SOC estimates"],
                *record["SOC deviations"],
                *device.plant.soc,
                record["Solver success"],
            )
        )
    source.close()
    cells = range(1, len(guess) + 1)
    names = [
        f"Cell {i} {kind}" for kind in ("estimate", "deviation", "true") for i in cells
    ]
    table = pd.DataFrame(rows, columns=["Time [s]", *names, "Solver success"])
    table.to_csv(DATA / f"live_{soc}_{seed}.csv", index=False)


def save(figure: plt.Figure, name: str) -> None:
    """Write a figure as PDF."""
    figure.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)


def limit(axis: plt.Axes, value: float, text: str) -> None:
    """Draw a horizontal limit with its label."""
    axis.axhline(value, color=GREY, lw=1, ls=(0, (5, 3)), zorder=1)
    axis.annotate(
        text,
        (1, value),
        xycoords=("axes fraction", "data"),
        xytext=(0, 2),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=GREY,
        fontsize=8,
    )


def plot_parameters() -> None:
    """Open-circuit voltage and resistances of the default cell."""
    param = ParameterValues.lgm50_pack()
    ocv, rc = param["OCV table"], param["RC table"]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), layout="constrained")
    axes[0].plot(100 * ocv["SOC"], ocv["Open-circuit voltage [V]"], color=BLUE)
    axes[0].set(xlabel="SOC [%]", ylabel="Open-circuit voltage [V]")
    for name, label, color, marker in (
        ("Ohmic resistance [Ohm]", "$R_0$", BLUE, "o"),
        ("RC1 resistance [Ohm]", "$R_1$", ORANGE, "s"),
        ("RC2 resistance [Ohm]", "$R_2$", AQUA, "^"),
    ):
        axes[1].plot(
            100 * rc["SOC"],
            1e3 * rc[name],
            color=color,
            marker=marker,
            ms=4,
            label=label,
        )
    axes[1].set(
        xlabel="SOC [%]", ylabel="Resistance at 25 °C [m$\\Omega$]", ylim=(0, None)
    )
    axes[1].legend(ncols=3, loc="upper right")
    save(figure, "parameters")


def plot_requests() -> None:
    """Requested power of the three scenarios."""
    figure, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.6), layout="constrained")
    for axis, scenario in zip(axes, SCENARIOS.values(), strict=True):
        time = np.arange(0, scenario.duration, 5.0)
        power = scenario.request(time) / 1e3
        axis.fill_between(time / 60, power, 0, color=BLUE, alpha=0.12, lw=0)
        axis.plot(time / 60, power, color=BLUE, lw=1.2)
        axis.axhline(0, color=GREY, lw=0.8)
        axis.set_title(scenario.label, loc="left", fontsize=9, fontweight="bold")
        axis.set(ylabel="Power [kW]", xlim=(0, scenario.duration / 60))
    axes[0].set_ylim(0, 9)
    for start, end, text in (
        (0, 11, "Leave"),
        (11, 51, "Cruise out"),
        (51, 91, "Fishing, winch"),
        (91, 129, "Cruise back"),
        (129, 140, "Harbour"),
    ):
        axes[0].text((start + end) / 2, 8.2, text, ha="center", fontsize=8, color=GREY)
    axes[-1].set_xlabel("Time [min]")
    save(figure, "requests")


def plot_run(name: str) -> None:
    """Four panels with the result of one scenario."""
    data = pd.read_csv(DATA / f"{name}.csv")
    time = data["Time [s]"] / 60
    figure, axes = plt.subplots(
        2, 2, figsize=(WIDTH, 4.0), sharex=True, layout="constrained"
    )
    (current, soc), (voltage, temperature) = axes
    current.plot(time, data["Requested current [A]"], color=ORANGE, label="Requested")
    current.plot(time, data["Current [A]"], color=BLUE, label="Applied")
    current.set_ylabel("Pack current [A]")
    current.legend(loc="best", fontsize=8)

    estimate = 100 * data.filter(like="SOC estimate").mean(axis=1)
    truth = 100 * data.filter(like="true SOC").mean(axis=1)
    soc.plot(time, truth, color=ORANGE, label="Simulated truth")
    soc.plot(time, estimate, color=BLUE, label="EKF estimate")
    soc.set_ylabel("Mean SOC [%]")
    soc.legend(loc="best", fontsize=8)
    low, high = estimate.min(), estimate.max()
    for value, text in ((10, "Min 10%"), (90, "Max 90%")):
        if low - 8 < value < high + 8:
            limit(soc, value, text)

    cells = data.filter(regex=r"^Cell \d+ voltage")
    voltage.plot(time, cells.max(axis=1), color=BLUE, label="Highest cell")
    voltage.plot(time, cells.min(axis=1), color=ORANGE, label="Lowest cell")
    voltage.set(xlabel="Time [min]", ylabel="Cell voltage [V]")
    if cells.to_numpy().max() > 4.1 and name == "fast_charge":
        limit(voltage, 4.2, "Max 4.20 V")
    voltage.legend(loc="best", fontsize=8)

    temperature.plot(
        time, data.filter(regex=r"^Cell \d+ temperature").max(axis=1), color=BLUE
    )
    temperature.set(xlabel="Time [min]", ylabel="Hottest cell [°C]")
    save(figure, f"run_{name}")


def plot_convergence() -> None:
    """Convergence of the EKF from a wrong initial SOC."""
    data = pd.read_csv(DATA / "boat_trip.csv")
    data = data[data["Time [s]"] <= 900]
    time = data["Time [s]"] / 60
    estimate = 100 * data.filter(like="SOC estimate").mean(axis=1)
    deviation = 200 * data.filter(like="SOC standard deviation").mean(axis=1)
    truth = 100 * data.filter(like="true SOC").mean(axis=1)
    figure, axis = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained")
    axis.fill_between(
        time,
        estimate - deviation,
        estimate + deviation,
        color=BLUE,
        alpha=0.15,
        lw=0,
        label="±2σ",
    )
    axis.plot(time, truth, color=ORANGE, label="Simulated truth")
    axis.plot(time, estimate, color=BLUE, label="EKF estimate")
    axis.set(xlabel="Time [min]", ylabel="Mean SOC [%]", xlim=(0, 15))
    axis.legend(ncols=3)
    save(figure, "ekf_convergence")


def plot_solver() -> None:
    """Distribution of the solve time in the three scenarios."""
    figure, axis = plt.subplots(figsize=(WIDTH, 2.2), layout="constrained")
    colors = (BLUE, ORANGE, AQUA)
    styles = ("-", "--", "-.")
    for (name, scenario), color, style in zip(
        SCENARIOS.items(), colors, styles, strict=True
    ):
        times = 1e3 * np.sort(pd.read_csv(DATA / f"{name}.csv")["Solve time [s]"])
        share = 100 * np.arange(1, len(times) + 1) / len(times)
        axis.step(
            times, share, color=color, ls=style, label=scenario.label, where="post"
        )
    axis.set(xlabel="Solve time [ms]", ylabel="Share of steps [%]", xscale="log")
    axis.set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
    axis.minorticks_off()
    axis.legend(loc="lower right")
    save(figure, "solve_time")


def plot_ocv() -> None:
    """Open-circuit voltage of both templates on the same scale."""
    figure, axes = plt.subplots(
        1, 2, figsize=(WIDTH, 2.4), sharex=True, layout="constrained"
    )
    for axis, param, title in (
        (axes[0], ParameterValues.lgm50_pack(), "LG M50 (NMC)"),
        (axes[1], ParameterValues.lfp_pack(), "Generic LFP"),
    ):
        table = param["OCV table"]
        voltage = table["Open-circuit voltage [V]"]
        axis.plot(100 * table["SOC"], voltage, color=BLUE)
        middle = np.interp(0.6, table["SOC"], voltage)
        axis.set_title(title, loc="left", fontsize=9, fontweight="bold")
        axis.set(xlabel="SOC [%]", ylim=(middle - 0.5, middle + 0.5))
    axes[0].set_ylabel("Open-circuit voltage [V]")
    save(figure, "ocv_templates")


def read_live(soc: int, seed: int) -> tuple:
    """Return time [min], estimate, deviation and truth [%], and the failed solves."""
    data = pd.read_csv(DATA / f"live_{soc}_{seed}.csv")
    values = (
        100 * data.filter(like=kind).to_numpy()
        for kind in ("estimate", "deviation", "true")
    )
    return data["Time [s]"] / 60, *values, int((~data["Solver success"]).sum())


def print_live() -> None:
    """Print the range over all seeds for the table of the validation chapter."""
    for soc in LIVE_SOC:
        rows = []
        for seed in LIVE_SEEDS:
            _, estimate, deviation, truth, n_failed = read_live(soc, seed)
            error = np.abs(estimate - truth)
            worst = error[-1].argmax()
            rows.append(
                (error[0].max(), error[-1, worst], 2 * deviation[-1, worst], n_failed)
            )
        low, high = np.min(rows, axis=0), np.max(rows, axis=0)
        ranges = [f"{a:.1f} to {b:.1f}" for a, b in zip(low, high, strict=True)]
        print(f"{soc}%: initial, final, 2 sigma, failed solves:", ", ".join(ranges))


def plot_live() -> None:
    """SOC of the worst cell in live mode, for several initial values."""
    figure, axes = plt.subplots(
        2, 2, figsize=(WIDTH, 4.0), sharex=True, layout="constrained"
    )
    for axis, soc in zip(axes.flat, LIVE_SOC, strict=True):
        time, estimate, deviation, truth, _ = read_live(soc, 0)
        worst = int(np.abs(estimate[-1] - truth[-1]).argmax())
        center, band = estimate[:, worst], 2 * deviation[:, worst]
        axis.fill_between(
            time,
            center - band,
            center + band,
            color=BLUE,
            alpha=0.15,
            lw=0,
            label="±2σ",
        )
        axis.plot(time, truth[:, worst], color=ORANGE, label="Simulated truth")
        axis.plot(time, center, color=BLUE, label="EKF estimate")
        axis.set_title(f"Start at {soc}%", loc="left", fontsize=9, fontweight="bold")
        axis.set(xlim=(0, LIVE_MINUTES), ylim=(0, 60) if soc < 40 else (40, 100))
    axes[0, 0].legend(fontsize=8, loc="upper right", ncols=2)
    for axis in axes[:, 0]:
        axis.set_ylabel("SOC of the worst cell [%]")
    for axis in axes[1]:
        axis.set_xlabel("Time [min]")
    save(figure, "live_soc")


def main() -> None:
    """Simulate where needed and draw every figure."""
    DATA.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    missing = [name for name in SCENARIOS if not (DATA / f"{name}.csv").exists()]
    with ProcessPoolExecutor(3) as executor:
        list(executor.map(simulate, missing))
        for soc, seed in itertools.product(LIVE_SOC, LIVE_SEEDS):
            if not (DATA / f"live_{soc}_{seed}.csv").exists():
                executor.submit(simulate_live, soc, seed)
    plot_parameters()
    plot_requests()
    for name in SCENARIOS:
        plot_run(name)
    plot_convergence()
    plot_solver()
    plot_ocv()
    plot_live()
    print_live()


if __name__ == "__main__":
    main()
