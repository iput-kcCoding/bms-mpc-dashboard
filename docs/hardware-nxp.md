# Live data from an NXP battery cell controller

The dashboard can show a real pack that is measured by an NXP cell controller such as the
**BMA7426** (up to 26 cells). It listens to a CAN bus and never sends a frame, so the MPC is
**advisory**.

> **Status:** tested with a virtual device only. It has not been connected to an NXP board or
> a battery. It is not a safety function: protection belongs in the hardware and firmware.

## Why a microcontroller is needed

The BMA7426 speaks SPI (type `SB`) or NXP's isolated two-wire TPL (type `TB`), not CAN. The
evaluation board EVBMA7X2YDT1 carries the TPL type. A microcontroller must therefore read the
cell controller and send the readings over CAN:

```text
cells or BATT26EMULATOR
  -> EVBMA7X2YDT1 (BMA7426, TPL)
  -> TPL gateway, e.g. KIT6X02AS2T1 (SPI to TPL)
  -> microcontroller with CAN: NXP driver + firmware/can_bridge
  -> USB-CAN adapter
  -> bms-mpc-dashboard
```

The register map and the driver come from NXP (full data sheet and BMS SDK); they are not part
of this repository. The CAN protocol below was defined for this project. It is **not** an NXP
protocol, and KIT6X02AF2T1 (CAN to TPL) does not send it.

## Try it without hardware

```bash
pip install -e ".[hardware]"
bms-mpc-dashboard --can demo --pack examples/lfp_8s_80ah.json
```

`demo` starts a virtual device that sends the real frames over an in-process CAN bus.

## Connect real hardware (Linux)

```bash
sudo ip link set can0 up type can bitrate 500000
candump can0                     # optional check, from can-utils
bms-mpc-dashboard --can socketcan:can0 --pack examples/lfp_8s_80ah.json
```

Other adapters work through [python-can](https://python-can.readthedocs.io), for example
`--can pcan:PCAN_USBBUS1 --can-bitrate 500000`. `--can-base-id 0x600` moves the identifiers.

## What the hardware does and does not provide

| Dashboard input | Source | Note |
|---|---|---|
| Cell voltages | Cell controller | 8 to 26 cells on the BMA7426 |
| Temperatures | Up to 13 analog inputs | Fewer sensors than cells, see below |
| **Pack current** | **Separate sensor** | The short data sheet lists no current measurement |
| Balancing state | Cell controller | Shown per cell; the dashboard does not control it |
| Faults | Firmware | Shown in the status chip |
| Impedance (EIS) | Not used yet | The dashboard has no EIS view |

- **Current:** without a sensor, clear `current_valid`. The dashboard then assumes 0 A and shows
  a warning. This is right for the slider emulator, but wrong for a pack under load.
- **Temperature:** by default the sensors are spread evenly over the cells. Set
  `"Temperature sensor of each cell"` in the pack file to a list of sensor indices from 0.
- **Cell numbers:** the dashboard counts from 1, NXP documents from 0. On the BMA7426, cells 18
  to 25 sit electrically below cell 0. The firmware decides which cell is sent first.
- **Emulator:** BATT26EMULATOR gives 1.2 to 3.3 V per cell and no pack current. It exercises
  communication, display and under-voltage, but not over-voltage, SOC or the MPC.

## Pack file

A JSON file names a template (`lfp` or `lgm50`) and replaces any parameter of
`parameters.py`. The number of cells must match what the device reports.

```json
{
  "Template": "lfp",
  "Number of cells in series": 8,
  "Cell capacity [A.h]": 80.0,
  "OCV table": "my_ocv.csv",
  "RC table": "my_rc.csv"
}
```

The LFP template is **generic**: tables from a virtual pulse test on the 2.3 A.h cell of the
PyBaMM set `Prada2013`, scaled with capacity. Current limits, mass and cooling are assumptions.
Replace them with measured tables and data sheet values before drawing conclusions.

### SOC accuracy with LFP

The open-circuit voltage of LFP is almost flat between about 45 and 70% SOC, where 2 mV can be
about 7% SOC. Simulations of 25 minutes with the virtual device (8 cells, 2 mV noise, start from
the first voltage):

| True initial SOC | Initial error | Error at the end | Reported 2σ at the end | Failed solves of 150 |
|---|---|---|---|---|
| 30% | 1.0 to 1.7% | 0.1% | 0.6 to 0.8% | 0 |
| 60% | 13.2 to 15.4% | 7.9 to 10.3% | 2.4 to 3.7% | 0 |
| 80% | 16.5 to 18.1% | 0.2 to 0.3% | 0.8 to 1.7% | 1 |
| 90% | 7.0 to 9.0% | 4.0 to 7.2% | 1.8 to 4.1% | 2 to 6 |

Errors are those of the worst cell, as the range over four sets of cell spread and noise
(`docs/manual/tools/make_figures.py` repeats the runs). After a start at 60 or 90% the true SOC
lies outside the reported band in 7 of 8 runs. The filter does not model hysteresis, so a real LFP cell will
probably do worse. When a solve fails, the dashboard uses the clipped request.

## Protocol, version 1

Classical CAN, 11-bit identifiers, 8 data bytes, little-endian. The default base identifier is
`0x500`. [`bms_can_bridge.dbc`](../firmware/can_bridge/bms_can_bridge.dbc) describes all signals
for tools such as SavvyCAN or `cantools`.

| Identifier | Frame | Content |
|---|---|---|
| base + 0x00 | Status, **first** | uptime [ms] `u32`, scan counter `u8`, cells `u8`, sensors `u8`, version `u8` |
| base + 0x01 | Pack | current [mA] `i32`, **positive on discharge**; stack voltage [mV] `u32` |
| base + 0x10 to 0x16 | Cells | four voltages per frame, `i16`, 0.2 mV per bit |
| base + 0x20 to 0x23 | Temperatures | four sensors per frame, `i16`, 0.1 °C per bit |
| base + 0x02 | End, **last** | balancing mask `u32`, faults `u16`, scan counter `u8`, flags `u8` (bit 0: current valid) |

- The raw value -32768 marks an invalid reading.
- A scan is used only if all its frames arrive between Status and End with equal counters.
- Send one scan every 100 to 500 ms. With 26 cells and 13 sensors a scan has 14 frames.
- The dashboard resamples to 1 s with the uptime of the device. Interruptions up to 10 s are
  interpolated and counted. After a longer one, or a reset of the device, the run stops until
  **Restart**, because the state of the estimator would be wrong.

| Fault bit | Meaning | Fault bit | Meaning |
|---|---|---|---|
| 0 | Cell over-voltage | 4 | AFE communication |
| 1 | Cell under-voltage | 5 | AFE internal |
| 2 | Over-temperature | 6 | Open cell wire |
| 3 | Over-current | 7 | Contactor open |

## Firmware

[`firmware/can_bridge`](../firmware/can_bridge) holds the sender in plain C99 without
dependencies, for any microcontroller. Fill `bms_scan_t` and pass a function that queues a frame:

```c
static bool can_send(uint32_t id, const uint8_t data[8]);  /* your CAN driver */

bms_scan_t scan = {.n_cells = 8, .n_temperatures = 4};
scan.uptime_ms = now_ms;                    /* time of the measurement */
/* fill the voltages, temperatures, current and faults from your drivers */
bms_can_send_scan(&scan, counter++, can_send);
```

The transmit queue must hold a whole scan, or `can_send` must wait for a free slot. Set a cell
voltage or temperature to `BMS_INVALID` when its reading failed. A test compiles this code and
compares its frames with the Python encoder byte by byte.

## Sources

- NXP, BMA7424xB; BMA7426xB, product short data sheet, Rev. 1.0, 31 August 2026
- NXP, UM12465, EVBMA7x2yDT1 user manual, Rev. 1.0, 11 June 2026
- NXP, UM12308, 26-cell slider battery pack emulator, Rev. 2.0, 9 February 2026
