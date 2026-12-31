"""Parameter values, kept separate from the model equations."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from bms_mpc_dashboard.exceptions import ParameterError

KELVIN = 273.15

# Sources: [1] LG M50T datasheet, [2] batterydesign.net LG M50 page,
# [3] PyBaMM "Chen2020" via scripts/identify_ecm.py, [A] assumption to be replaced.
_LGM50_PACK = {
    # Cell
    "Cell capacity [A.h]": 5.1532,  # [3]
    "Lower voltage cut-off [V]": 2.5,  # [1]
    "Upper voltage cut-off [V]": 4.2,  # [1]
    "Maximum cell charge current [A]": 3.395,  # [1], 0.7C at 25 to 45 degC
    "Maximum cell discharge current [A]": 7.275,  # [1], 1.5C at 25 to 55 degC
    "Cell mass [kg]": 0.068,  # [2]
    "Cell specific heat capacity [J.kg-1.K-1]": 900.0,  # [A]
    "Cell cooling conductance [W.K-1]": 0.06,  # [A]
    "Reference temperature [K]": 298.15,  # [3]
    "Resistance activation energy [J.mol-1]": 20000.0,  # [A]
    # Pack
    "Number of cells in series": 14,
    "Number of cells in parallel": 20,
    "Balancing current [A]": 0.5,  # [A]
    "Balancing SOC threshold": 0.005,  # [A]
    # One sensor index per cell, from 0. None spreads the sensors evenly.
    "Temperature sensor of each cell": None,
    # Protection
    "Over-voltage trip [V]": 4.25,  # [1]
    "Under-voltage trip [V]": 2.4,  # [A], datasheet protection is 2.0 V
    "Over-temperature trip [K]": 55.0 + KELVIN,  # [1]
    # Sensors
    "Voltage noise standard deviation [V]": 0.002,  # [A]
    "Current noise standard deviation [A]": 0.1,  # [A], pack current
    "Temperature noise standard deviation [K]": 0.1,  # [A]
    # Larger than the sensor noise, to leave room for model error
    "Estimator voltage deviation [V]": 0.005,  # [A]
    # Cell-to-cell spread
    "Capacity spread (relative standard deviation)": 0.01,  # [A]
    "Resistance spread (relative standard deviation)": 0.05,  # [A]
    "Initial SOC spread (standard deviation)": 0.008,  # [A]
}

# Sources: [4] PyBaMM "Prada2013" via scripts/identify_ecm.py, scaled with capacity,
# [5] NXP UM12308 section 4.3.3, [A] assumption: replace with the cell datasheet.
_LFP_REFERENCE_CAPACITY = 2.30345  # [4], [A.h]
_LFP_PACK = _LGM50_PACK | {
    "Cell capacity [A.h]": 80.0,  # [A]
    "Lower voltage cut-off [V]": 2.5,  # [A], usual for LFP
    "Upper voltage cut-off [V]": 3.65,  # [A], usual for LFP
    "Maximum cell charge current [A]": 40.0,  # [A], 0.5C
    "Maximum cell discharge current [A]": 80.0,  # [A], 1C
    "Cell mass [kg]": 1.6,  # [A]
    "Cell specific heat capacity [J.kg-1.K-1]": 1000.0,  # [A]
    "Cell cooling conductance [W.K-1]": 0.4,  # [A]
    "Number of cells in series": 8,
    "Number of cells in parallel": 1,
    # Mean at 3.3 V with 2 x 68 Ohm on EVBMA7X2YDT1, odd and even cells in turn.
    "Balancing current [A]": 0.012,  # [5]
    # Large, since a lasting error of a few mV is many percent of SOC on the plateau.
    "Estimator voltage deviation [V]": 0.05,  # [A], tuned in simulation
    "Over-voltage trip [V]": 3.75,  # [A]
    "Under-voltage trip [V]": 2.3,  # [A]
}


def _read_tables(cell: str) -> dict[str, pd.DataFrame]:
    data = resources.files("bms_mpc_dashboard") / "data"
    tables = {}
    for name, prefix in (("OCV table", "ocv"), ("RC table", "rc")):
        with (data / f"{prefix}_{cell}.csv").open() as handle:
            tables[name] = pd.read_csv(handle)
    return tables


class ParameterValues(Mapping):
    """
    Dictionary of parameter values with checked names.

    Parameters
    ----------
    values : mapping
        Parameter values by name.
    """

    def __init__(self, values: Mapping[str, object]):
        self._values = dict(values)

    @classmethod
    def lgm50_pack(cls) -> ParameterValues:
        """Return the default 14s20p pack of LG M50 cells."""
        return cls(_LGM50_PACK | _read_tables("lgm50"))

    @classmethod
    def lfp_pack(cls, capacity: float = 80.0) -> ParameterValues:
        """
        Return a generic 8s1p LFP pack.

        The tables describe the 2.3 A.h cell of the PyBaMM set ``Prada2013``. They are
        scaled with capacity, so they only approximate a specific commercial cell.

        Parameters
        ----------
        capacity : float, optional
            Cell capacity [A.h].
        """
        param = cls(_LFP_PACK | _read_tables("lfp"))
        ratio = capacity / _LFP_REFERENCE_CAPACITY
        table = param["RC table"].copy()
        for name in table:
            if "resistance" in name:
                table[name] /= ratio
            elif "capacitance" in name:
                table[name] *= ratio
        relative = capacity / param["Cell capacity [A.h]"]
        scaled = {
            name: param[name] * relative
            for name in (
                "Maximum cell charge current [A]",
                "Maximum cell discharge current [A]",
                "Cell mass [kg]",
            )
        }
        param.update(scaled | {"Cell capacity [A.h]": capacity, "RC table": table})
        return param

    @classmethod
    def from_file(cls, path: str | Path) -> ParameterValues:
        """
        Read a pack from a JSON file.

        The key ``Template`` is "lgm50" or "lfp". All other keys are parameter names
        that replace the value of the template. ``OCV table`` and ``RC table`` are paths
        of CSV files relative to the JSON file. An LFP capacity rescales the template.

        Parameters
        ----------
        path : str or pathlib.Path
            Path of the JSON file.

        Raises
        ------
        ParameterError
            If the file cannot be read or has an unknown name.
        """
        path = Path(path)
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ParameterError(f"Cannot read '{path}': {error}") from error
        if not isinstance(values, dict):
            raise ParameterError(f"'{path.name}' must hold one JSON object")
        template = values.pop("Template", None)
        if template == "lgm50":
            param = cls.lgm50_pack()
        elif template == "lfp":
            param = cls.lfp_pack(float(values.get("Cell capacity [A.h]", 80.0)))
        else:
            raise ParameterError(f"'Template' in '{path.name}' must be lgm50 or lfp")
        for name in ("OCV table", "RC table"):
            if name in values:
                try:
                    table = pd.read_csv(path.parent / values[name])
                except (OSError, ValueError) as error:
                    raise ParameterError(f"Cannot read the {name}: {error}") from error
                missing = set(param[name]) - set(table) - {"Fit RMSE [mV]"}
                if missing:
                    raise ParameterError(f"The {name} needs {sorted(missing)}")
                values[name] = table
        param.update(values)
        return param

    def __getitem__(self, name: str):
        if name not in self._values:
            raise ParameterError(f"Parameter '{name}' not found")
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def copy(self) -> ParameterValues:
        """Return a copy that can be updated independently."""
        return ParameterValues(self._values)

    def update(self, values: Mapping[str, object]) -> None:
        """
        Overwrite existing parameters.

        Parameters
        ----------
        values : mapping
            New values by name.

        Raises
        ------
        ParameterError
            If a name does not exist yet, which is usually a typing error.
        """
        unknown = set(values) - set(self._values)
        if unknown:
            raise ParameterError(f"Unknown parameters: {sorted(unknown)}")
        self._values.update(values)

    @property
    def nominal_pack_voltage(self) -> float:
        """Pack open-circuit voltage at 50% SOC [V]."""
        table = self["OCV table"]
        ocv = np.interp(0.5, table["SOC"], table["Open-circuit voltage [V]"])
        return float(ocv * self["Number of cells in series"])
