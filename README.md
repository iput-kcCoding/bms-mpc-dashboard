# BMS and MPC dashboard

[![PyPI](https://img.shields.io/pypi/v/bms-mpc-dashboard)](https://pypi.org/project/bms-mpc-dashboard/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25825070.svg)](https://doi.org/10.5281/zenodo.25825070)

A live dashboard, written in Python, for a lithium-ion pack with an extended Kalman
filter (EKF) and a nonlinear model predictive controller (MPC). It shows what a normal
BMS monitor does not: the MPC prediction, the current limits, the uncertainty of the SOC
estimate, the estimated cell resistance and the solver time.

It runs on a **simulated pack** by default, can replay a recorded CSV log, and can listen to a
real BMS over CAN.

![Dashboard during the fishing boat scenario](https://raw.githubusercontent.com/iput-kcCoding/bms-mpc-dashboard/main/docs/images/dashboard-boat-trip.gif)

*Simulated fishing boat trip of 140 minutes, shown about 500 times faster than real time. The
dotted lines are the MPC prediction, which shows the winch load before it starts.*

## Quick start

```bash
pip install bms-mpc-dashboard
bms-mpc-dashboard
```

Open <http://127.0.0.1:8050>. Python 3.10 or later is needed. For development, from a copy
of the repository:

```bash
conda env create -f environment.yml   # pinned versions, or: pip install -e ".[dev]"
conda activate bms-mpc-dashboard
pytest
```

The [manual] explains the dashboard, the theory, the validation and how to customise it.

| Command | Effect |
|---|---|
| `bms-mpc-dashboard --scenario fast_charge` | Start with another scenario (`boat_trip`, `fast_charge`, `peak_shaving`) |
| `bms-mpc-dashboard --replay log.csv` | Replay a recorded log |
| `bms-mpc-dashboard --can demo --pack examples/lfp_8s_80ah.json` | Live mode with a virtual BMS (needs `pip install "bms-mpc-dashboard[hardware]"`; the pack files are in the repository) |
| `bms-mpc-dashboard --can socketcan:can0 --pack my_pack.json` | Live mode with real hardware |
| `bms-mpc-dashboard --port 8060` | Use another port |

The server listens on this computer only. `--host 0.0.0.0` opens it to the network, but
there is no login, so use it only on a network you trust.

## Conventions

- Current and power are **positive on discharge**, as in PyBaMM.
- SI units internally; names carry their unit, for example `"Current [A]"`.

## Control loop

Each control step (Ts = 10 s) does the following:

1. One EKF per cell group estimates SOC, two RC voltages, temperature and a resistance
   scale from current, voltage and temperature, sampled every 1 s.
2. Bisection on the cell model gives the largest charge and discharge current that all
   cells can hold for 10 s.
3. The MPC tracks the requested power over N = 30 steps (5 min).
4. The first planned current is applied. If the solver fails, the request is clipped to
   the limits from step 2. A protection trip opens the contactor until a restart.

### Optimal control problem

| Item | Choice |
|---|---|
| Model | 2RC Thevenin with a lumped thermal balance, for the lowest and the highest cell |
| States | SOC, two RC voltages and temperature for each of the two cells |
| Input | Cell current, -3.395 A to 7.275 A |
| Cost | (power error / 1C power)² + 0.1 (current change / 1C)² + slack penalty |
| Limits (soft) | 2.51 to 4.19 V, SOC 10 to 90%, temperature 45 °C |
| Transcription | Multiple shooting, exact solution of the RC pairs with table values frozen over a step |
| Solver | IPOPT through CasADi, exact Hessian, warm start |

The request is known over the horizon (preview). With a measured load that is not known in
advance, `requested_power` of the data source should return a forecast.

`MPCSettings(solver="sqpmethod")` selects an SQP method with the QP solver qrqp. It is used
to cross-check single solutions only: in closed loop it sometimes failed or took
several seconds.

## Parameters and where they come from

Default pack: 14s20p LG M50, about 103 A.h and 5.3 kWh.

| Parameters | Source |
|---|---|
| Open-circuit voltage, capacity, R0, R1, C1, R2, C2 | Virtual pulse tests (0.5C, 180 s) on the PyBaMM DFN with the `Chen2020` parameter set, `scripts/identify_ecm.py` |
| Voltage limits, 0.7C charge at 25 to 45 °C, 1.5C discharge at 25 to 55 °C | LG M50T datasheet |
| Cell mass 0.068 kg | batterydesign.net, LG M50 page |
| **Assumptions, not measured:** heat capacity, cooling conductance, activation energy of the resistances, cell-to-cell spread, sensor noise, balancing current | Edit in `parameters.py` |

The datasheet allows only 0.3C charging below 25 °C. This temperature dependence is **not**
modelled, so do not use the default charge limit below 25 °C.

To use another cell or pack, write a JSON file and pass it with `--pack`, see
[Pack file](https://github.com/iput-kcCoding/bms-mpc-dashboard/blob/main/docs/hardware-nxp.md#pack-file). A generic LFP template is included.

## Your own data

A CSV log needs these columns:

| Column | Note |
|---|---|
| `Time [s]` | Strictly increasing |
| `Current [A]` | Pack current, positive on discharge |
| `Cell 1 voltage [V]`, `Cell 2 voltage [V]`, ... | One per series cell group |
| `Cell 1 temperature [degC]`, ... or `Temperature [degC]` | Per cell, or one for all |
| `Requested power [W]` | Optional; the measured power is used otherwise |

In a replay the MPC is **advisory**: it shows what it would do, but the pack follows the
log. The initial SOC comes from the first voltage, so start the log near rest. The cell
parameters must match the pack; use `--pack` to describe another pack.
**Download log** in the dashboard writes a file in this format.

## Live hardware

A microcontroller that reads a battery cell controller, such as the NXP BMA7426, can publish its
readings with a small CAN protocol. The dashboard listens and shows an **advisory** MPC; it never
sends a command. The protocol, a C99 sender, a DBC file and the limits of this mode are described
in [Live data from an NXP battery cell controller](https://github.com/iput-kcCoding/bms-mpc-dashboard/blob/main/docs/hardware-nxp.md).

This mode was tested with a virtual device only, **not on hardware**. It is not a safety function.
For another connection, subclass `DataSource` in `sources.py`.

## Validation

`python scripts/validate.py` repeats these checks. The "model" check needs PyBaMM
(`pip install -e ".[identification]"`).

Results on 2026-12-22 (Intel Xeon 2.30 GHz cloud machine with 4 virtual cores, Ubuntu 24.04,
Python 3.13, package versions in `environment.yml`). Not run on Ubuntu 22.04. All results
are **simulations**.

| Scenario | Cell voltage [V] | Max. temperature [°C] | SOC RMSE / max error after 10 min | Solve time mean / p99 / max [ms] | Failed solves |
|---|---|---|---|---|---|
| Boat trip | 3.231 to 4.096 | 36.4 | 0.14% / 0.47% | 49 / 116 / 148 | 0 of 840 |
| Fast charge | 3.508 to 4.188 | 39.5 | 0.61% / 1.21% | 79 / 198 / 664 | 0 of 720 |
| Peak shaving | 3.377 to 3.818 | 35.1 | 0.07% / 0.21% | 44 / 91 / 130 | 0 of 1080 |

- **2RC model against the PyBaMM DFN**, isothermal at 25 °C with the currents of the
  scenarios: RMSE 7.2 mV and max 49.7 mV (boat trip), 7.2 mV and 20.8 mV (peak shaving),
  12.4 mV and 25.5 mV (fast charge, only the first 337 of 720 samples, because the DFN then
  reached a voltage cut-off).
- **IPOPT against SQP** on 12 random problems, each solved from scratch: largest difference
  8.2e-5 in cost and 0.05 A in pack current.
- **Balances** over one hour: charge error 8e-14 A.h, heat error 0.016 J of 389.5 J.
- **Sensitivity**, first 40 min of the boat trip with a 34 °C limit, where the MPC has to
  cut power (1.506 kWh requested; 1.503 and 1.507 kWh for Ts = 20 s and 5 s). The measured
  maximum was 34.3 °C in every case, with 0.1 K sensor noise. These runs shared the
  processor, so compare their solve times only roughly.

| Setting | Delivered energy [kWh] | Mean solve time [ms] |
|---|---|---|
| N = 30, Ts = 10 s (default) | 1.293 | 118 |
| N = 15, Ts = 10 s | 1.294 | 43 |
| N = 60, Ts = 10 s | 1.286 | 214 |
| N = 60, Ts = 5 s | 1.291 | 196 |
| N = 15, Ts = 20 s | 1.294 | 52 |
| Rate weight 1 instead of 0.1 | 1.295 | 96 |

## Limitations

- The simulated pack and the MPC use the same model structure. They differ in cell spread,
  noise and time discretisation, so the closed-loop results are probably optimistic for a
  real pack.
- Cells in a parallel group share the current equally. Hysteresis, reversible heat, ageing
  and heat exchange between cells are not modelled.
- Capacity is not estimated, so SOC errors grow with capacity spread.
- Solve times are for a PC. They say nothing about a microcontroller.
- All browser tabs share one session.

## Layout

| Path | Content |
|---|---|
| `src/bms_mpc_dashboard/model.py` | Symbolic cell model used by the plant, the EKF and the MPC |
| `estimator.py`, `limits.py`, `controller.py` | EKF, peak-current limits, MPC |
| `live.py`, `can_protocol.py`, `virtual_device.py` | Live source over CAN, its protocol and a virtual BMS |
| `sources.py`, `plant.py`, `scenarios.py` | Simulated pack, CSV replay, load requests |
| `engine.py`, `session.py` | Control loop and background thread |
| `app/` | Dash page, figures and styles |
| `firmware/`, `examples/` | C sender and DBC file, pack files |
| `scripts/`, `tests/` | Identification, validation and pytest tests |

## Citation

Please cite the software with the DOI [10.5281/zenodo.25825070](https://doi.org/10.5281/zenodo.25825070),
which always leads to the latest version. [CITATION.cff] holds the full data. The default cell comes from the
`Chen2020` parameter set of PyBaMM, so please cite its source too: C.-H. Chen et al.,
Journal of The Electrochemical Society 167 (2020) 080534,
[doi:10.1149/1945-7111/ab9050](https://doi.org/10.1149/1945-7111/ab9050).

## Development

The software, its tests and its manual were developed with the assistance of an AI model
(Claude, Anthropic).

## License

- **Code:** [BSD 3-Clause](https://github.com/iput-kcCoding/bms-mpc-dashboard/blob/main/LICENSE). This includes the Python and JavaScript files in
  `docs/manual/examples` and `docs/manual/tools`.
- **Manual:** text, figures and screenshots in `docs/manual` are licensed under
  [Creative Commons Attribution 4.0 International](https://github.com/iput-kcCoding/bms-mpc-dashboard/blob/main/docs/manual/LICENSE) (CC BY 4.0).

The archives in `dist` were made before the license files were added. The same licenses
apply to their contents. Dependencies such as CasADi (LGPL-3.0) keep their own licenses.

[manual]: https://github.com/iput-kcCoding/bms-mpc-dashboard/blob/main/docs/manual/bms-mpc-dashboard-manual.pdf
[CITATION.cff]: https://github.com/iput-kcCoding/bms-mpc-dashboard/blob/main/CITATION.cff
