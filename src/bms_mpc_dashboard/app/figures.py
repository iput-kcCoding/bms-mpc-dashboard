"""Plotly figures of the dashboard."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from bms_mpc_dashboard.app.theme import THEMES, Theme
from bms_mpc_dashboard.parameters import KELVIN, ParameterValues
from bms_mpc_dashboard.session import Snapshot

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
FIGURE_NAMES = (
    "soc",
    "current",
    "voltage",
    "temperature",
    "deviation",
    "resistance",
    "solver",
)


def _base_figure(theme: Theme, y_title: str, x_title: str = "Time [min]") -> go.Figure:
    figure = go.Figure()
    axis = {
        "gridcolor": theme.grid,
        "linecolor": theme.axis,
        "zeroline": False,
        "tickfont": {"color": theme.muted, "size": 12},
        "title": {"font": {"color": theme.muted, "size": 12}},
    }
    figure.update_layout(
        height=270,
        margin={"l": 56, "r": 16, "t": 34, "b": 44},
        paper_bgcolor=theme.surface,
        plot_bgcolor=theme.surface,
        font={"family": FONT, "color": theme.ink, "size": 12},
        hovermode="x unified",
        hoverlabel={"bgcolor": theme.surface, "font": {"color": theme.ink}},
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1.02,
            "yanchor": "bottom",
            "font": {"color": theme.muted},
        },
        # Keep the zoom of the user while the data refreshes.
        uirevision="constant",
    )
    figure.update_xaxes(axis | {"showgrid": False}, title_text=x_title)
    figure.update_yaxes(axis, title_text=y_title)
    return figure


def _line(figure, x, y, name, color, **options) -> None:
    line = {"color": color, "width": 2} | options.pop("line", {})
    figure.add_scatter(x=x, y=y, name=name, mode="lines", line=line, **options)


def _plan(figure, x, y, name, color, **options) -> None:
    _line(figure, x, y, name, color, line={"dash": "dot"} | options, legendrank=1100)


def _limit(figure, theme, value, name, position="top left") -> None:
    figure.add_hline(
        y=value,
        line={"color": theme.muted, "width": 1.5, "dash": "6px,4px"},
        layer="below",
        annotation={
            "text": name,
            "font": {"color": theme.muted, "size": 11},
        },
        annotation_position=position,
    )


def _include(figure, values, limits=(), margin=0.08, minimum_span=0.0) -> None:
    """Set the y-range from the data, plus those limits that are close to it."""
    values = np.concatenate([np.ravel(v) for v in values])
    low, high = np.nanmin(values), np.nanmax(values)
    span = max(high - low, minimum_span)
    middle = (low + high) / 2
    low, high = min(low, middle - span / 2), max(high, middle + span / 2)
    for limit in limits:
        if low - 0.6 * span <= limit <= high + 0.6 * span:
            low, high = min(low, limit), max(high, limit)
    pad = margin * (high - low)
    figure.update_yaxes(range=[low - pad, high + 1.5 * pad])


def _table(records: list[dict], name: str) -> np.ndarray:
    return np.array([record[name] for record in records])


def make_figures(
    snapshot: Snapshot,
    parameter_values: ParameterValues,
    mode: str = "light",
    window: float | None = 1800.0,
) -> dict[str, go.Figure]:
    """
    Draw all figures from one snapshot.

    Parameters
    ----------
    snapshot : Snapshot
        Present state of the session.
    parameter_values : ParameterValues
        Parameters, used for the limits.
    mode : str, optional
        "light" or "dark".
    window : float, optional
        Length of the history to show [s], or None for everything.

    Returns
    -------
    dict
        Figures by the names in ``FIGURE_NAMES``.
    """
    theme = THEMES[mode]
    figures = {
        "soc": _base_figure(theme, "SOC [%]"),
        "current": _base_figure(theme, "Current [A], + discharge"),
        "voltage": _base_figure(theme, "Cell voltage [V]"),
        "temperature": _base_figure(theme, "Temperature [°C]"),
        "deviation": _base_figure(theme, "Deviation [mV]", "Cell group"),
        "resistance": _base_figure(theme, "Resistance [% of table]", "Cell group"),
        "solver": _base_figure(theme, "Solve time [ms]"),
    }
    records = snapshot.records
    if not records:
        return figures
    if window is not None:
        start = records[-1]["Time [s]"] - window
        records = [record for record in records if record["Time [s]"] > start]
    solution, limits, dt = snapshot.solution, snapshot.limits, snapshot.settings.dt
    param = parameter_values

    time = _table(records, "Time [s]") / 60
    # The plan was made at the start of the latest control step.
    nodes = (
        records[-1]["Time [s]"] - dt + dt * np.arange(len(solution.current) + 1)
    ) / 60

    # State of charge
    figure = figures["soc"]
    estimate = 100 * _table(records, "SOC estimates").mean(axis=1)
    band = 200 * _table(records, "SOC deviations").mean(axis=1)
    true = 100 * _table(records, "True SOC").mean(axis=1)
    plan = 50 * (solution.states_low[0] + solution.states_high[0])
    figure.add_scatter(
        x=np.concatenate([time, time[::-1]]),
        y=np.concatenate([estimate + band, (estimate - band)[::-1]]),
        fill="toself",
        fillcolor=theme.primary_wash,
        line={"width": 0},
        hoverinfo="skip",
        name="±2σ",
        legendrank=1050,
    )
    if np.isfinite(true).any():
        _line(figure, time, true, "Simulated truth", theme.secondary)
    _line(figure, time, estimate, "EKF estimate", theme.primary)
    _plan(figure, nodes, plan, "MPC prediction", theme.primary)
    soc_limits = 100 * limits.soc_min, 100 * limits.soc_max
    _limit(figure, theme, soc_limits[0], f"Min {soc_limits[0]:.0f}%")
    _limit(figure, theme, soc_limits[1], f"Max {soc_limits[1]:.0f}%")
    _include(figure, [estimate, true, plan], soc_limits, minimum_span=4)
    figure.update_traces(hovertemplate="%{y:.1f}%", selector={"mode": "lines"})

    # Pack current
    figure = figures["current"]
    requested = _table(records, "Requested current [A]")
    current = _table(records, "Current [A]")
    discharge_limit = _table(records, "Discharge current limit [A]")
    charge_limit = -_table(records, "Charge current limit [A]")
    label = "Applied" if snapshot.is_controllable else "Measured"
    step = {"shape": "vh"}
    limit_line = step | {"width": 1.5, "dash": "6px,4px"}
    for values, name in (
        (discharge_limit, "Peak limits (10 s)"),
        (charge_limit, "Charge limit"),
    ):
        _line(
            figure,
            time,
            values,
            name,
            theme.muted,
            line=limit_line,
            showlegend=name.startswith("Peak"),
            legendrank=1200,
        )
    _line(figure, time, requested, "Requested", theme.secondary, line=step)
    _line(figure, time, current, label, theme.primary, line=step)
    planned = np.append(solution.current, solution.current[-1])
    _plan(figure, nodes, planned, "MPC plan", theme.primary, shape="hv")
    figure.update_traces(hovertemplate="%{y:.1f} A")

    # Cell voltages
    figure = figures["voltage"]
    voltages = _table(records, "Cell voltages [V]")
    v_min, v_max = (
        param["Lower voltage cut-off [V]"],
        param["Upper voltage cut-off [V]"],
    )
    highest, lowest = voltages.max(axis=1), voltages.min(axis=1)
    _line(figure, time, highest, "Highest cell", theme.primary)
    _line(figure, time, lowest, "Lowest cell", theme.secondary)
    _plan(figure, nodes[1:], solution.voltage_high, "Plan, highest", theme.primary)
    _plan(figure, nodes[1:], solution.voltage_low, "Plan, lowest", theme.secondary)
    _limit(figure, theme, v_max, f"Max {v_max:.2f} V")
    _limit(figure, theme, v_min, f"Min {v_min:.2f} V")
    values = [highest, lowest, solution.voltage_high, solution.voltage_low]
    _include(figure, values, (v_min, v_max), minimum_span=0.1)
    figure.update_traces(hovertemplate="%{y:.3f} V")

    # Temperature
    figure = figures["temperature"]
    hottest = _table(records, "Cell temperatures [degC]").max(axis=1)
    plan = solution.states_high[3] - KELVIN
    maximum = limits.temperature_max - KELVIN
    _line(figure, time, hottest, "Hottest cell", theme.primary)
    _plan(figure, nodes, plan, "MPC prediction", theme.primary)
    _limit(figure, theme, maximum, f"Max {maximum:.0f} °C")
    _include(figure, [hottest, plan], (maximum,), minimum_span=4)
    figure.update_traces(hovertemplate="%{y:.1f} °C")

    # Cell-to-cell comparison
    last = records[-1]
    cells = np.arange(1, len(last["Cell voltages [V]"]) + 1)
    deviation = 1e3 * (last["Cell voltages [V]"] - last["Cell voltages [V]"].mean())
    marker = {"size": 11, "line": {"width": 2, "color": theme.surface}}
    figure = figures["deviation"]
    balancing = np.asarray(last["Balancing"], dtype=bool)
    for active, name, color, symbol in (
        (False, "Not balancing", theme.primary, "circle"),
        (True, "Balancing (bleed on)", theme.secondary, "diamond"),
    ):
        chosen = balancing == active
        figure.add_scatter(
            x=cells[chosen],
            y=deviation[chosen],
            name=name,
            mode="markers",
            marker=marker | {"color": color, "symbol": symbol},
            hovertemplate="%{y:+.1f} mV",
            showlegend=True,
        )
    _include(figure, [deviation, [0]], minimum_span=20)

    figure = figures["resistance"]
    resistance = 100 * last["Resistance scales"]
    figure.add_scatter(
        x=cells,
        y=resistance,
        mode="markers",
        name="EKF estimate",
        marker=marker | {"color": theme.primary},
        hovertemplate="%{y:.0f}%",
    )
    _limit(figure, theme, 100, "")
    _include(figure, [resistance, [100]], minimum_span=30)
    for name in ("deviation", "resistance"):
        figures[name].update_xaxes(tickvals=cells, range=[0.4, len(cells) + 0.6])

    # Solver
    figure = figures["solver"]
    solve_time = 1e3 * _table(records, "Solve time [s]")
    percentile = float(np.percentile(solve_time, 99))
    figure.add_scatter(
        x=time,
        y=solve_time,
        customdata=_table(records, "Solver iterations"),
        mode="markers",
        name="Solve time",
        marker={"size": 5, "color": theme.primary},
        hovertemplate="%{y:.1f} ms, %{customdata} iterations",
    )
    _limit(figure, theme, percentile, f"p99 {percentile:.0f} ms")
    figure.update_yaxes(range=[0, 1.15 * solve_time.max()])

    horizon = nodes[-1]
    for name in ("soc", "current", "voltage", "temperature"):
        figures[name].update_xaxes(range=[time[0] - dt / 60, horizon])
        figures[name].add_vline(
            x=nodes[1], line={"color": theme.axis, "width": 1}, layer="below"
        )
    return figures
