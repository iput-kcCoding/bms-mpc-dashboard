"""Dash application: callbacks that connect the page to the session."""

from __future__ import annotations

import numpy as np
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from bms_mpc_dashboard.app.figures import FIGURE_NAMES, make_figures
from bms_mpc_dashboard.app.layout import TILES, make_layout
from bms_mpc_dashboard.parameters import KELVIN, ParameterValues
from bms_mpc_dashboard.session import DashboardSession, Snapshot

TABLE_COLUMNS = {
    "Time [min]": lambda r: f"{r['Time [s]'] / 60:.1f}",
    "Requested [A]": lambda r: f"{r['Requested current [A]']:.1f}",
    "Current [A]": lambda r: f"{r['Current [A]']:.1f}",
    "Discharge limit [A]": lambda r: f"{r['Discharge current limit [A]']:.0f}",
    "Charge limit [A]": lambda r: f"{r['Charge current limit [A]']:.0f}",
    "SOC [%]": lambda r: f"{100 * r['SOC estimates'].mean():.1f}",
    "Lowest cell [V]": lambda r: f"{r['Cell voltages [V]'].min():.3f}",
    "Highest cell [V]": lambda r: f"{r['Cell voltages [V]'].max():.3f}",
    "Hottest cell [°C]": lambda r: f"{r['Cell temperatures [degC]'].max():.1f}",
    "Solve time [ms]": lambda r: f"{1e3 * r['Solve time [s]']:.1f}",
    "Iterations": lambda r: str(r["Solver iterations"]),
}


def make_status(snapshot: Snapshot) -> tuple[str, str]:
    """Return the status text and its severity class."""
    if snapshot.error:
        return "✕ Error", "critical"
    if not snapshot.records:
        if snapshot.link is not None and snapshot.is_running:
            return "○ Collecting the first samples", "neutral"
        return "○ Ready", "neutral"
    last = snapshot.records[-1]
    link = snapshot.link
    if link is not None and snapshot.is_running:
        if link.is_stale:
            return f"▲ No data for {link.age:.0f} s", "serious"
        if link.faults:
            return f"✕ BMS reports: {', '.join(link.faults)}", "critical"
    if last["Trip reason"]:
        return f"✕ Tripped: {last['Trip reason']}", "critical"
    if not last["Solver success"]:
        return "▲ MPC failed, fallback active", "serious"
    if snapshot.is_finished:
        return "■ Finished", "neutral"
    if not snapshot.is_running:
        return "‖ Paused", "neutral"
    if link is not None and link.warnings:
        return f"▲ {'; '.join(link.warnings)}", "warning"
    if last["Active limits"]:
        return f"▲ Limited by {' and '.join(last['Active limits'])}", "warning"
    return "● Following request", "good"


def make_tiles(snapshot: Snapshot) -> dict[str, tuple[str, str]]:
    """Return value and note of each tile."""
    if not snapshot.records:
        return {name: ("–", "") for name, _ in TILES}
    last = snapshot.records[-1]
    soc, true = last["SOC estimates"].mean(), last["True SOC"].mean()
    soc_note = f"±{200 * last['SOC deviations'].mean():.1f}% (2σ)"
    if np.isfinite(true):
        soc_note += f", simulated {100 * true:.1f}%"
    current = last["Current [A]"]
    direction = "at rest"
    if abs(current) > 1:
        direction = "discharging" if current > 0 else "charging"
    voltages, temperatures = last["Cell voltages [V]"], last["Cell temperatures [degC]"]
    solve_time = 1e3 * np.array([r["Solve time [s]"] for r in snapshot.records])
    return {
        "soc": (f"{100 * soc:.1f}%", soc_note),
        "power": (
            f"{last['Power [W]'] / 1e3:.2f} kW",
            f"requested {last['Requested power [W]'] / 1e3:.2f} kW",
        ),
        "voltage": (
            f"{last['Pack voltage [V]']:.1f} V",
            f"cell spread {1e3 * np.ptp(voltages):.0f} mV",
        ),
        "current": (f"{current:.1f} A", direction),
        "temperature": (
            f"{temperatures.max():.1f} °C",
            f"cell {int(np.argmax(temperatures)) + 1}",
        ),
        "discharge": (f"{last['Discharge current limit [A]']:.0f} A", ""),
        "charge": (f"{last['Charge current limit [A]']:.0f} A", ""),
        "solver": (
            f"{solve_time[-1]:.0f} ms",
            f"mean {solve_time.mean():.0f}, p99 {np.percentile(solve_time, 99):.0f}, "
            f"max {solve_time.max():.0f} ms",
        ),
    }


def _controller_table(snapshot: Snapshot) -> html.Table:
    settings, limits, link = snapshot.settings, snapshot.limits, snapshot.link
    advisory = "Advisory (replay)" if link is None else "Advisory (live, listen only)"
    rows = {
        "Mode": "Closed loop" if snapshot.is_controllable else advisory,
        "Horizon": f"N = {settings.horizon}, Ts = {settings.dt:.0f} s",
        "Solver": {"sqpmethod": "CasADi SQP with qrqp", "ipopt": "IPOPT"}[
            settings.solver
        ],
        "SOC window": f"{100 * limits.soc_min:.0f} to {100 * limits.soc_max:.0f}%",
        "Temperature limit": f"{limits.temperature_max - KELVIN:.0f} °C",
        "Voltage back-off": f"{1e3 * limits.voltage_margin:.0f} mV",
    }
    if link is not None:
        rows |= {
            "Last scan": f"{link.age:.1f} s ago"
            + (" (stale)" if link.is_stale else ""),
            "Scans": f"{link.n_scans} received, {link.n_rejected} rejected",
            "Interpolated samples": str(link.n_interpolated),
            "BMS faults": ", ".join(link.faults) or "none",
            "Warnings": "; ".join(link.warnings) or "none",
        }
    if snapshot.solution is not None:
        solution = snapshot.solution
        failures = sum(not r["Solver success"] for r in snapshot.records)
        rows |= {
            "Latest status": f"{solution.status}, {solution.iterations} iterations",
            "Optimal cost": f"{solution.cost:.4g}",
            "Constraint violation": f"{max(solution.max_slack, 0):.2g} (scaled)",
            "Failed solves": f"{failures} of {len(snapshot.records)}",
        }
    return html.Table(
        [html.Tr([html.Th(name), html.Td(value)]) for name, value in rows.items()]
    )


def _sample_table(snapshot: Snapshot) -> html.Table:
    rows = [
        html.Tr([html.Td(show(record)) for show in TABLE_COLUMNS.values()])
        for record in reversed(snapshot.records[-20:])
    ]
    head = html.Thead(html.Tr([html.Th(name) for name in TABLE_COLUMNS]))
    return html.Table([head, html.Tbody(rows)], className="samples")


def create_app(
    session: DashboardSession, parameter_values: ParameterValues | None = None
) -> Dash:
    """
    Create the web application.

    Parameters
    ----------
    session : DashboardSession
        Session to display and control.
    parameter_values : ParameterValues, optional
        Parameters used to draw the limits, those of the session by default.

    Returns
    -------
    dash.Dash
        Application, to be started with ``run``.
    """
    param = parameter_values or session.parameter_values
    app = Dash(__name__, title="BMS and MPC dashboard", update_title=None)
    app.layout = lambda: make_layout(
        session.config,
        session.replay_path is not None,
        session.live_source is not None,
    )

    @app.callback(
        Output("source", "children"),
        Output("status", "children"),
        Output("status", "className"),
        Output("run", "children"),
        Output("message", "children"),
        Output("controller", "children"),
        Output("table", "children"),
        *[Output(f"tile-{name}", "children") for name, _ in TILES],
        *[Output(f"note-{name}", "children") for name, _ in TILES],
        *[Output(f"figure-{name}", "figure") for name in FIGURE_NAMES],
        Input("tick", "n_intervals"),
        Input("run", "n_clicks"),
        Input("restart", "n_clicks"),
        Input("window", "value"),
        Input("mode", "data"),
        Input("scenario", "value"),
        Input("speed", "value"),
        Input("soc-max", "value"),
        Input("temperature-max", "value"),
        Input("ambient", "value"),
        Input("faults", "value"),
    )
    def refresh(
        _tick,
        _run,
        _restart,
        window,
        mode,
        scenario,
        speed,
        soc_max,
        temperature_max,
        ambient,
        faults,
    ):
        trigger = ctx.triggered_id
        if trigger == "run":
            session.pause() if session.is_running else session.start()
        elif trigger == "restart":
            session.restart()
            session.start()
        elif trigger not in (None, "tick", "window", "mode"):
            session.configure(
                scenario=scenario,
                speed=float(speed),
                soc_max=soc_max / 100,
                temperature_max_degC=temperature_max,
                ambient_degC=ambient,
                faults=tuple(faults or ()),
            )
        snapshot = session.snapshot()
        status, severity = make_status(snapshot)
        tiles = make_tiles(snapshot)
        length = None if window == "all" else 60 * float(window)
        figures = make_figures(snapshot, param, mode or "light", length)
        return (
            snapshot.source_label,
            status,
            f"chip {severity}",
            "Pause" if snapshot.is_running else "Start",
            snapshot.error,
            _controller_table(snapshot),
            _sample_table(snapshot),
            *[tiles[name][0] for name, _ in TILES],
            *[tiles[name][1] for name, _ in TILES],
            *[figures[name] for name in FIGURE_NAMES],
        )

    @app.callback(
        Output("mode", "data"),
        Input("theme", "n_clicks"),
        State("mode", "data"),
        prevent_initial_call=True,
    )
    def toggle_mode(_clicks, mode):
        return "light" if mode == "dark" else "dark"

    @app.callback(
        Output("root", "className"), Output("theme", "children"), Input("mode", "data")
    )
    def apply_mode(mode):
        mode = mode or "light"
        return f"root {mode}", "Light mode" if mode == "dark" else "Dark mode"

    @app.callback(
        Output("log-file", "data"),
        Input("download", "n_clicks"),
        prevent_initial_call=True,
    )
    def download(_clicks):
        data = session.to_dataframe()
        if data.empty:
            return no_update
        return dcc.send_data_frame(data.to_csv, "bms_mpc_log.csv", index=False)

    return app
