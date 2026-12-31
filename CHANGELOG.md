# Changelog

## Unreleased

- Live data over CAN (`--can`), listen only, for a microcontroller that reads a cell controller
  such as the NXP BMA7426. Includes a C99 sender, a DBC file and a virtual device. Not tested on
  hardware.
- Pack files in JSON (`--pack`) and a generic LFP template.
- The uncertainty of the initial SOC follows from the open-circuit voltage curve in live mode.
- Manual: new chapter on live data, pack files, LFP validation and an updated API chapter.
- Fix: the limits in the figures use the parameters of the session, not always the LG M50.
- Fix: a steep open-circuit voltage curve no longer gives a spline that decreases with SOC.

## 0.1.0 (2026-12-31)

First public release.

- Dash page with the MPC prediction, the current limits, the uncertainty of the state of
  charge, the estimated resistance and the solver time.
- Simulated 14s20p LG M50 pack with sensor noise, cell spread and faults.
- Extended Kalman filter per cell group, peak-current limits and nonlinear MPC with IPOPT.
- Scenarios for a fishing boat trip, fast charging and peak shaving.
- Replay of recorded CSV logs.
- Manual as PDF with LaTeX sources.
