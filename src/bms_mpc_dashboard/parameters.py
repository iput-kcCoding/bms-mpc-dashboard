"""Parameter values, kept separate from the model equations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from importlib import resources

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
    # Protection
    "Over-voltage trip [V]": 4.25,  # [1]
    "Under-voltage trip [V]": 2.4,  # [A], datasheet protection is 2.0 V
    "Over-temperature trip [K]": 55.0 + KELVIN,  # [1]
    # Sensors
    "Voltage noise standard deviation [V]": 0.002,  # [A]
    "Current noise standard deviation [A]": 0.1,  # [A], pack current
    "Temperature noise standard deviation [K]": 0.1,  # [A]
    # Cell-to-cell spread
    "Capacity spread (relative standard deviation)": 0.01,  # [A]
    "Resistance spread (relative standard deviation)": 0.05,  # [A]
    "Initial SOC spread (standard deviation)": 0.008,  # [A]
}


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
        data = resources.files("bms_mpc_dashboard") / "data"
        tables = {}
        for name, file in (
            ("OCV table", "ocv_lgm50.csv"),
            ("RC table", "rc_lgm50.csv"),
        ):
            with (data / file).open() as handle:
                tables[name] = pd.read_csv(handle)
        return cls(_LGM50_PACK | tables)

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
