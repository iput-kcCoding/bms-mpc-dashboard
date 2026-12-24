"""Background session that runs the control loop for the dashboard."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bms_mpc_dashboard.controller import MPCSettings, MPCSolution
from bms_mpc_dashboard.engine import ControlLoop
from bms_mpc_dashboard.limits import OperatingLimits
from bms_mpc_dashboard.parameters import KELVIN, ParameterValues
from bms_mpc_dashboard.plant import PackPlant
from bms_mpc_dashboard.scenarios import SCENARIOS
from bms_mpc_dashboard.sources import (
    CSVReplaySource,
    SimulatedSource,
    initial_soc_from_voltage,
)

logger = logging.getLogger(__name__)

REPLAY = "replay"
WEAK_CELL = 4
INITIAL_SOC_ERROR = -0.08


@dataclass
class SessionConfig:
    """
    User choices made in the dashboard.

    Parameters
    ----------
    scenario : str
        Key in ``SCENARIOS`` or "replay".
    speed : float
        Simulated seconds per real second.
    soc_max, soc_min : float
        State-of-charge window.
    temperature_max_degC : float
        Maximum cell temperature.
    ambient_degC : float
        Ambient temperature.
    faults : tuple of str
        Active faults, "weak_cell" and "cooling_loss".
    """

    scenario: str = "boat_trip"
    speed: float = 60.0
    soc_max: float = 0.9
    soc_min: float = 0.1
    temperature_max_degC: float = 45.0
    ambient_degC: float = 32.0
    faults: tuple[str, ...] = ()


@dataclass
class Snapshot:
    """Consistent copy of everything the dashboard shows."""

    records: list[dict] = field(default_factory=list)
    solution: MPCSolution | None = None
    settings: MPCSettings = field(default_factory=MPCSettings)
    limits: OperatingLimits = field(default_factory=OperatingLimits)
    source_label: str = ""
    is_controllable: bool = True
    is_running: bool = False
    is_finished: bool = False
    error: str = ""


class DashboardSession:
    """
    Own the control loop and step it in a background thread.

    One session is shared by all browser tabs, so they all show the same run.

    Parameters
    ----------
    config : SessionConfig, optional
        Initial configuration.
    replay_path : str or pathlib.Path, optional
        Log that can be selected as a scenario.
    parameter_values : ParameterValues, optional
        Cell and pack parameters.
    seed : int, optional
        Seed of the simulated spread and noise.
    """

    def __init__(
        self,
        config: SessionConfig | None = None,
        replay_path: str | Path | None = None,
        parameter_values: ParameterValues | None = None,
        seed: int = 0,
    ):
        self.config = config or SessionConfig()
        self.replay_path = replay_path
        self._parameter_values = parameter_values or ParameterValues.lgm50_pack()
        self._seed = seed
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._closed = False
        self._error = ""
        self._thread: threading.Thread | None = None
        self.loop = self._create_loop()

    def _create_loop(self) -> ControlLoop:
        config = self.config
        param = self._parameter_values.copy()
        settings = MPCSettings()
        ambient = config.ambient_degC + KELVIN
        if config.scenario == REPLAY:
            source = CSVReplaySource(self.replay_path, settings.dt)
            param.update({"Number of cells in series": source.n_series})
            initial_soc = initial_soc_from_voltage(param, source.read())
        else:
            scenario = SCENARIOS[config.scenario]
            plant = PackPlant(param, scenario.initial_soc, ambient, seed=self._seed)
            source = SimulatedSource(plant, scenario.request)
            # Start from a wrong SOC, so that the convergence of the EKF is visible.
            initial_soc = np.full(plant.n_series, scenario.initial_soc)
            initial_soc += INITIAL_SOC_ERROR
        loop = ControlLoop(param, source, initial_soc, ambient, settings)
        self._apply_live_settings(loop)
        return loop

    def _apply_live_settings(self, loop: ControlLoop) -> None:
        config = self.config
        loop.limits.soc_min = config.soc_min
        loop.limits.soc_max = config.soc_max
        loop.limits.temperature_max = config.temperature_max_degC + KELVIN
        ambient = config.ambient_degC + KELVIN
        loop.estimator.ambient_temperature = ambient
        if isinstance(loop.source, SimulatedSource):
            plant = loop.source.plant
            plant.ambient_temperature = ambient
            plant.cooling_scale = 0.3 if "cooling_loss" in config.faults else 1.0
            plant.fault_resistance_scale[:] = 1.0
            if "weak_cell" in config.faults:
                plant.fault_resistance_scale[WEAK_CELL] = 1.8

    def configure(self, **changes) -> None:
        """
        Change the configuration.

        A new scenario restarts the run; other changes act immediately.

        Parameters
        ----------
        **changes
            New values for fields of ``SessionConfig``.
        """
        with self._lock:
            scenario = changes.get("scenario", self.config.scenario)
            restart = scenario != self.config.scenario
            for name, value in changes.items():
                setattr(self.config, name, value)
            if restart:
                self._reset_loop()
            else:
                self._apply_live_settings(self.loop)

    def _reset_loop(self) -> None:
        self._error = ""
        self.loop = self._create_loop()

    def restart(self) -> None:
        """Start the present scenario again from the beginning."""
        with self._lock:
            self._reset_loop()

    @property
    def is_running(self) -> bool:
        """Whether the control loop is being stepped."""
        return self._running.is_set()

    def _is_finished(self) -> bool:
        if self.config.scenario == REPLAY:
            return self.loop.source.finished
        return self.loop.time >= SCENARIOS[self.config.scenario].duration

    def start(self) -> None:
        """Run the control loop in the background."""
        self._running.set()
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()

    def pause(self) -> None:
        """Hold the control loop."""
        self._running.clear()

    def close(self) -> None:
        """Stop the background thread."""
        self._closed = True
        self._running.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _work(self) -> None:
        while True:
            self._running.wait()
            if self._closed:
                return
            start = time.perf_counter()
            with self._lock:
                try:
                    if self._is_finished():
                        self._running.clear()
                    else:
                        self.loop.step()
                except Exception as error:  # keep the web server informative
                    logger.exception("Control loop stopped")
                    self._error = f"Control loop stopped: {error}"
                    self._running.clear()
                period = self.loop.settings.dt / self.config.speed
            # Always yield briefly, so that callbacks can take the lock.
            time.sleep(max(period - (time.perf_counter() - start), 0.002))

    def snapshot(self) -> Snapshot:
        """Return the present state for display."""
        with self._lock:
            loop = self.loop
            limits = loop.limits
            return Snapshot(
                records=list(loop.records),
                solution=loop.solution,
                settings=loop.settings,
                limits=OperatingLimits(
                    limits.soc_min,
                    limits.soc_max,
                    limits.temperature_max,
                    limits.voltage_margin,
                ),
                source_label=loop.source.label,
                is_controllable=loop.source.is_controllable,
                is_running=self.is_running,
                is_finished=self._is_finished(),
                error=self._error,
            )

    def to_dataframe(self) -> pd.DataFrame:
        """Return the log of the present run."""
        with self._lock:
            return self.loop.to_dataframe()
