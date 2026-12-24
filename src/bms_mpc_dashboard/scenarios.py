"""Synthetic load scenarios for the simulated pack."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scenario:
    """
    Load request and initial conditions of a simulation.

    Parameters
    ----------
    label : str
        Name shown in the dashboard.
    request : callable
        Function that maps time [s] to requested pack power [W].
    initial_soc : float
        Mean initial state of charge.
    ambient_temperature_degC : float
        Default ambient temperature.
    duration : float
        Time after which the scenario ends [s].
    """

    label: str
    request: Callable[[np.ndarray], np.ndarray]
    initial_soc: float
    ambient_temperature_degC: float
    duration: float


def _fast_charge(time: np.ndarray) -> np.ndarray:
    return np.full_like(time, -6000.0)


def _boat_trip(time: np.ndarray) -> np.ndarray:
    # Departure, cruise out, fishing with a winch, cruise back, harbour.
    minute = time / 60
    corners = [0, 1, 2, 10, 11, 50, 51, 90, 91, 128, 129, 140]
    power = [0, 0, 3500, 3500, 2000, 2000, 300, 300, 2400, 2400, 800, 800]
    winch = np.where((minute > 51) & (minute < 90) & (minute % 10 < 1), 7300, 0)
    return np.interp(minute, corners, power) + winch


def _peak_shaving(time: np.ndarray) -> np.ndarray:
    # Slow daily shape, compressed to three hours, plus fast load steps.
    hour = time / 3600
    slow = 2600 * np.sin(2 * np.pi * hour / 1.5)
    steps = 1500 * np.sign(np.sin(2 * np.pi * time / 420))
    return slow + steps


SCENARIOS = {
    "boat_trip": Scenario("Fishing boat trip", _boat_trip, 0.88, 32.0, 8400.0),
    "fast_charge": Scenario("Fast charge", _fast_charge, 0.15, 32.0, 7200.0),
    "peak_shaving": Scenario("BESS peak shaving", _peak_shaving, 0.5, 30.0, 10800.0),
}
