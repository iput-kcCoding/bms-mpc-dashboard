from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pytest

from bms_mpc_dashboard.app.application import create_app, make_status
from bms_mpc_dashboard.app.figures import FIGURE_NAMES, make_figures
from bms_mpc_dashboard.exceptions import DataSourceError
from bms_mpc_dashboard.session import REPLAY, DashboardSession, SessionConfig
from bms_mpc_dashboard.sources import CSVReplaySource


@pytest.fixture(scope="module")
def session():
    session = DashboardSession()
    for _ in range(40):
        session.loop.step()
    return session


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_figures(session, param, mode):
    figures = make_figures(session.snapshot(), param, mode, None)
    assert tuple(figures) == FIGURE_NAMES
    assert all(len(figure.data) > 0 for figure in figures.values())


def test_page_and_first_callback(session):
    client = create_app(session).server.test_client()
    assert client.get("/").status_code == 200
    dependencies = client.get("/_dash-dependencies").get_json()
    main = next(d for d in dependencies if "figure-soc" in d["output"])
    values = {
        "window": "30",
        "mode": "light",
        "scenario": "boat_trip",
        "speed": "60",
        "soc-max": 90,
        "temperature-max": 45,
        "ambient": 32,
        "faults": [],
    }
    inputs = [i | {"value": values.get(i["id"])} for i in main["inputs"]]
    names = main["output"].strip(".").split("...")
    outputs = [dict(zip(("id", "property"), n.split("."), strict=True)) for n in names]
    response = client.post(
        "/_dash-update-component",
        data=json.dumps(
            {
                "output": main["output"],
                "outputs": outputs,
                "inputs": inputs,
                "changedPropIds": ["tick.n_intervals"],
            }
        ),
        content_type="application/json",
    )
    assert response.status_code == 200
    content = response.get_json()["response"]
    assert content["tile-soc"]["children"].endswith("%")
    assert content["run"]["children"] == "Start"


def test_background_thread_runs_and_pauses():
    session = DashboardSession(SessionConfig(speed=1000))
    assert make_status(session.snapshot()) == ("○ Ready", "neutral")
    session.start()
    deadline = time.monotonic() + 20
    while len(session.snapshot().records) < 3 and time.monotonic() < deadline:
        time.sleep(0.05)
    session.pause()
    assert len(session.snapshot().records) >= 3
    session.configure(scenario="fast_charge")
    assert session.snapshot().records == []
    session.close()


def test_live_settings_do_not_restart(session):
    count = len(session.loop.records)
    session.configure(soc_max=0.8, faults=("weak_cell",))
    assert len(session.loop.records) == count
    assert session.loop.limits.soc_max == 0.8
    assert session.loop.source.plant.fault_resistance_scale.max() == 1.8


def test_log_can_be_replayed(session, tmp_path):
    path = tmp_path / "log.csv"
    data = session.to_dataframe()
    data.to_csv(path, index=False)
    replay = DashboardSession(SessionConfig(scenario=REPLAY), replay_path=path)
    while not replay.loop.source.finished:
        record = replay.loop.step()
    assert not replay.snapshot().is_controllable
    assert np.isnan(record["True SOC"]).all()
    soc = data.filter(like="true SOC").iloc[-1].mean()
    assert record["SOC estimates"].mean() == pytest.approx(soc, abs=0.02)


@pytest.mark.parametrize(
    "columns, message",
    [
        ({"Time [s]": [0, 1]}, "needs the columns"),
        (
            {"Time [s]": [0, 1], "Current [A]": [0, 0], "Cell 1 voltage [V]": [3, 3]},
            "temperature",
        ),
        (
            {
                "Time [s]": [0, 0],
                "Current [A]": [0, 0],
                "Cell 1 voltage [V]": [3, 3],
                "Temperature [degC]": [25, 25],
            },
            "increase strictly",
        ),
    ],
)
def test_bad_log_gives_clear_error(tmp_path, columns, message):
    path = tmp_path / "bad.csv"
    pd.DataFrame(columns).to_csv(path, index=False)
    with pytest.raises(DataSourceError, match=message):
        CSVReplaySource(path, 10.0)
