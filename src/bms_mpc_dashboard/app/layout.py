"""Page layout."""

from __future__ import annotations

from dash import dcc, html

from bms_mpc_dashboard.scenarios import SCENARIOS
from bms_mpc_dashboard.session import LIVE, REPLAY, WEAK_CELL, SessionConfig

CHARTS = (
    ("soc", "State of charge", "Pack mean, with the MPC prediction"),
    ("current", "Pack current", "Request, applied current and MPC plan"),
    ("voltage", "Cell voltage", "Extreme cells, with the MPC prediction"),
    ("temperature", "Temperature", "Hottest cell, with the MPC prediction"),
    ("deviation", "Cell voltage deviation", "Difference from the pack mean, now"),
    (
        "resistance",
        "Cell resistance",
        "Estimate as a share of the parameter table (dashed: 100%)",
    ),
    ("solver", "MPC solve time", "One point per control step"),
)
TILES = (
    ("soc", "State of charge"),
    ("power", "Power"),
    ("voltage", "Pack voltage"),
    ("current", "Pack current"),
    ("temperature", "Hottest cell"),
    ("discharge", "Discharge limit, 10 s"),
    ("charge", "Charge limit, 10 s"),
    ("solver", "MPC solve time"),
)
WINDOWS = {"30": "Last 30 min", "60": "Last hour", "all": "Whole run"}


def _field(label: str, component, wide: bool = False) -> html.Div:
    class_name = "field field-wide" if wide else "field"
    return html.Div([html.Label(label), component], className=class_name)


def _slider(name: str, low: float, high: float, value: float, unit: str) -> dcc.Slider:
    middle = (low + high) / 2
    return dcc.Slider(
        id=name,
        min=low,
        max=high,
        step=1,
        value=value,
        marks={int(v): f"{v:.0f}{unit}" for v in (low, middle, high)},
        tooltip={"placement": "bottom"},
        allow_direct_input=False,
    )


def make_layout(
    config: SessionConfig, has_replay: bool, has_live: bool = False
) -> html.Div:
    """
    Build the page.

    Parameters
    ----------
    config : SessionConfig
        Initial values of the controls.
    has_replay : bool
        Whether a recorded log can be selected.
    has_live : bool, optional
        Whether connected hardware can be selected.

    Returns
    -------
    dash.html.Div
        Root component.
    """
    scenarios = {key: scenario.label for key, scenario in SCENARIOS.items()}
    if has_replay:
        scenarios[REPLAY] = "Replay of recorded log"
    if has_live:
        scenarios[LIVE] = "Live hardware over CAN"

    def dropdown(name, options, value):
        return dcc.Dropdown(options, value, id=name, clearable=False, searchable=False)

    header = html.Header(
        [
            html.Div(
                [
                    html.H1("BMS and MPC dashboard"),
                    html.Span(id="source", className="chip"),
                    html.Span(id="status", className="chip"),
                ],
                className="title",
            ),
            html.Div(
                [
                    html.Button("Start", id="run", className="primary"),
                    html.Button("Restart", id="restart"),
                    html.Button("Download log", id="download"),
                    html.Button("Dark mode", id="theme"),
                ],
                className="buttons",
            ),
        ]
    )
    controls = html.Section(
        [
            _field("Scenario", dropdown("scenario", scenarios, config.scenario)),
            _field(
                "Speed",
                dropdown(
                    "speed",
                    {"1": "1×, real time", "10": "10×", "60": "60×", "200": "200×"},
                    f"{config.speed:.0f}",
                ),
            ),
            _field("Show", dropdown("window", WINDOWS, "30")),
            _field(
                "Maximum SOC",
                _slider("soc-max", 50, 100, 100 * config.soc_max, "%"),
                wide=True,
            ),
            _field(
                "Maximum cell temperature",
                _slider("temperature-max", 35, 55, config.temperature_max_degC, "°C"),
                wide=True,
            ),
            _field(
                "Ambient temperature",
                _slider("ambient", 15, 45, config.ambient_degC, "°C"),
                wide=True,
            ),
            _field(
                "Injected faults (simulation only)",
                dcc.Checklist(
                    {
                        "weak_cell": f"Cell {WEAK_CELL + 1} at 180% resistance",
                        "cooling_loss": "Cooling reduced to 30%",
                    },
                    list(config.faults),
                    id="faults",
                ),
                wide=True,
            ),
        ],
        className="controls",
    )
    tiles = html.Section(
        [
            html.Div(
                [
                    html.Div(label, className="tile-label"),
                    html.Div("–", id=f"tile-{name}", className="tile-value"),
                    html.Div(id=f"note-{name}", className="tile-note"),
                ],
                className="tile",
            )
            for name, label in TILES
        ],
        className="tiles",
    )
    charts = [
        html.Div(
            [
                html.H2(title),
                html.P(subtitle),
                dcc.Graph(id=f"figure-{name}", config={"displaylogo": False}),
            ],
            className="card",
        )
        for name, title, subtitle in CHARTS
    ]
    charts.append(
        html.Div(
            [
                html.H2("Controller"),
                html.P("Problem set-up and latest solution"),
                html.Div(id="controller"),
            ],
            className="card",
        )
    )
    return html.Div(
        [
            header,
            html.Div(id="message"),
            controls,
            tiles,
            html.Section(charts, className="charts"),
            html.Details(
                [html.Summary("Latest samples as a table"), html.Div(id="table")],
                className="card",
            ),
            dcc.Interval(id="tick", interval=1000),
            dcc.Store(id="mode", data="light", storage_type="local"),
            dcc.Download(id="log-file"),
        ],
        id="root",
        className="root light",
    )
