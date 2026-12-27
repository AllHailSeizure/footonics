"""Independent 1.3 source/monitor calibration; write a reproducible JSON report.

Run after installing Footonics:
    python scripts/validate_sources.py --output outputs/source-calibration.json
No network, measured datasets, PML or material interfaces are involved.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from footonics.fdtd import C0, EPSILON0, MU0, Grid2D, Yee2D
from footonics.measurements import PlaneMonitor
from footonics.sources import DirectionalSource

# Predetermined gates, not fitted to measured results.
LIMITS = {
    "tone_flux_relative": 1e-10,
    "tone_phase_rad": 1e-10,
    "tone_complex_e_relative": 1e-10,
    "tone_reflected_fraction": 1e-20,
    "tone_scattered_e_relative": 1e-10,
    "tone_quadratic_relative": 1e-10,
    "tone_continuum_flux_relative": 0.02,
    "tone_continuum_phase_rad": 0.10,
    "pulse_flux_relative": 1e-3,
    "pulse_phase_rad": 1e-3,
    "pulse_reflected_fraction": 1e-8,
    "pulse_discrete_delay_relative": 1e-3,
    "pulse_discrete_centroid_relative": 1e-3,
    "pulse_continuum_delay_relative": 0.02,
    "pulse_relative_incident_floor": 1e-3,
    "pulse_absolute_incident_floor_w_m": 1e-15,
}
Z0 = math.sqrt(MU0 / EPSILON0)


def independent_reference(grid, frequency, ky, epsilon_r=1.0):
    """Solve sine-form dispersion and normal group velocity independently.

    No call to the production mode resolver, source or monitor internals.
    """
    omega = 2 * math.pi * frequency
    velocity = C0 / math.sqrt(epsilon_r)
    sin_term = (math.sin(omega * grid.dt / 2) / (velocity * grid.dt))**2
    sin_term -= (math.sin(ky * grid.dy / 2) / grid.dy)**2
    kx = 2 * math.asin(grid.dx * math.sqrt(sin_term)) / grid.dx
    continuum_kx = math.sqrt((omega / velocity)**2 - ky**2)
    # In discrete Maxwell's curl, the symbol is sin(k*h/2)/(h/2),
    # compared with sin(omega*dt/2)/(dt/2) in the time derivative.
    time_symbol = math.sin(omega * grid.dt / 2) / (grid.dt / 2)
    x_symbol = math.sin(kx * grid.dx / 2) / (grid.dx / 2)
    normal_fraction = velocity * x_symbol / time_symbol
    vg = velocity**2 * grid.dt * math.sin(kx * grid.dx) / (grid.dx * math.sin(omega * grid.dt))
    return kx, continuum_kx, normal_fraction, vg


def _relative(measured, expected):
    return float(abs(measured - expected) / abs(expected))


def _phase_ratio(measured, expected):
    return float(abs(np.angle(measured / expected)))


def _tone_run(polarization, *, oblique, amplitude, epsilon_r=1.0):
    # Vacuum wavelength = 1 m. Deliberately rectangular xy spacing
    # avoids a special discrete/continuum angle identity at 30 degrees.
    frequency = C0
    nx_cells = 16 if epsilon_r == 1 else 24
    steps_per_period = 2 * nx_cells
    grid = Grid2D(96, 40, 1 / nx_cells, 1 / 20, 1 / (steps_per_period * frequency))
    ky = 2 * math.pi / (grid.ny * grid.dy) if oblique else 0.0
    phase = 0.37
    solver = Yee2D(grid, polarization, epsilon_r=epsilon_r)
    source = DirectionalSource.harmonic(
        solver, frequency_hz=frequency, transverse_k=ky,
        start=8, stop=80, amplitude_v_m=amplitude, phase_rad=phase, epsilon_r=epsilon_r,
    )
    monitors = [PlaneMonitor(solver, i, epsilon_r=epsilon_r) for i in (24, 40)]
    # Closed TFSF slab: exact masked reference at t=0, two explicit
    # interface corrections and scattered regions on both sides. This
    # verifies steady-state phase/seam cancellation, not a turn-on pulse.
    state = source.initial_state()
    steps = 4 * steps_per_period
    for _ in range(steps):  # exactly four periods
        updated = source.step(solver, state)
        for monitor in monitors:
            monitor.record(state, updated)
        state = updated
    spectra = [monitor.spectrum([frequency], transverse_k=ky) for monitor in monitors]
    kx, continuum_kx, normal_fraction, _ = independent_reference(grid, frequency, ky, epsilon_r)
    impedance = Z0 / math.sqrt(epsilon_r)
    expected_power = 0.5 * grid.ny * grid.dy * amplitude**2 * normal_fraction / impedance
    continuum_fraction = continuum_kx / (2 * math.pi * frequency / (C0 / math.sqrt(epsilon_r)))
    continuum_power = 0.5 * grid.ny * grid.dy * amplitude**2 * continuum_fraction / impedance
    tangential_amplitude = amplitude if polarization == "TM_z" else amplitude * normal_fraction
    reference_e = [
        tangential_amplitude * np.exp(1j * (kx * (monitor.plane_x_m - source.start * grid.dx) + phase))
        for monitor in monitors
    ]
    measured = [s.forward_e_v_m[0] for s in spectra]
    powers = [float(s.incident_power_w_m[0]) for s in spectra]
    reflection = [float(s.reflected_fraction[0]) for s in spectra]
    dx = monitors[1].plane_x_m - monitors[0].plane_x_m
    e_components = ["Ez"] if polarization == "TM_z" else ["Ex", "Ey"]
    outside = np.r_[0:source.start, source.stop:grid.nx]
    scattered = max(float(np.max(np.abs(state.fields[name][outside, :]))) for name in e_components)
    errors = {
        "flux_two_plane_relative": _relative(powers[1], powers[0]),
        "flux_reference_relative": max(_relative(p, expected_power) for p in powers),
        "phase_discrete_rad": _phase_ratio(measured[1] / measured[0], np.exp(1j * kx * dx)),
        "complex_e_reference_relative": max(_relative(v, r) for v, r in zip(measured, reference_e)),
        "reflected_fraction_max": max(reflection),
        "scattered_e_relative": scattered / amplitude,
        "flux_continuum_relative": max(_relative(p, continuum_power) for p in powers),
        "phase_continuum_rad": _phase_ratio(measured[1] / measured[0], np.exp(1j * continuum_kx * dx)),
    }
    passed = all((
        errors["flux_two_plane_relative"] <= LIMITS["tone_flux_relative"],
        errors["flux_reference_relative"] <= LIMITS["tone_flux_relative"],
        errors["phase_discrete_rad"] <= LIMITS["tone_phase_rad"],
        errors["complex_e_reference_relative"] <= LIMITS["tone_complex_e_relative"],
        errors["reflected_fraction_max"] <= LIMITS["tone_reflected_fraction"],
        errors["scattered_e_relative"] <= LIMITS["tone_scattered_e_relative"],
        errors["flux_continuum_relative"] <= LIMITS["tone_continuum_flux_relative"],
        errors["phase_continuum_rad"] <= LIMITS["tone_continuum_phase_rad"],
    ))
    return {
        "config": {"grid": asdict(grid), "source": source.resolved_config(),
                   "monitor_x_indices": [m.x_index for m in monitors], "steps": steps,
                   "initial_state": "exact masked incident", "incident_angle_deg":
                   math.degrees(math.asin(ky / (2 * math.pi * frequency / (C0 / math.sqrt(epsilon_r)))))},
        "power_w_m": powers,
        "collocated_power_w_m": [float(s.collocated_power_w_m[0]) for s in spectra],
        "reflected_power_w_m": [float(s.reflected_power_w_m[0]) for s in spectra],
        "forward_e_v_m": [[float(v.real), float(v.imag)] for v in measured],
        "reference_power_w_m": expected_power,
        "continuum_power_w_m": continuum_power,
        "reference_kx_rad_m": kx,
        "continuum_kx_rad_m": continuum_kx,
        "errors": errors, "passed": passed,
    }


def tone_calibration(polarization, *, oblique, epsilon_r=1.0):
    low = _tone_run(polarization, oblique=oblique, amplitude=1, epsilon_r=epsilon_r)
    high = _tone_run(polarization, oblique=oblique, amplitude=2, epsilon_r=epsilon_r)
    ratio_error = max(_relative(b / a, 4) for a, b in zip(low["power_w_m"], high["power_w_m"]))
    return {
        "low": low, "high": high, "quadratic_power_ratio_relative": ratio_error,
        "passed": bool(low["passed"] and high["passed"]
                       and ratio_error <= LIMITS["tone_quadratic_relative"]),
    }


def pulse_calibration(polarization):
    frequency = C0
    # A one-plane pulse explicitly starts from zero. During the entire
    # 960-step record, even the numerical one-cell/step stencil cannot
    # travel around the 1100-cell periodic x direction and return to a
    # monitor. No assumed perfect absorption or hidden PML.
    grid = Grid2D(1100, 4, 1 / 16, 1 / 16, 1 / (32 * frequency))
    solver = Yee2D(grid, polarization)
    source = DirectionalSource.pulse(
        solver, center_frequency_hz=frequency, sigma_frequency_hz=0.1 * frequency,
        delay_s=12 / frequency, start=8, amplitude_v_m=1, tones=61,
    )
    monitors = [PlaneMonitor(solver, i) for i in (24, 56)]
    state = solver.initial_state()
    steps = 960
    minimum_wrap_steps = grid.nx - max(m.x_index for m in monitors) + source.start
    if steps >= minimum_wrap_steps:
        raise RuntimeError("pulse record is long enough to admit periodic wraparound")
    for _ in range(steps):
        updated = source.step(solver, state)
        for monitor in monitors:
            monitor.record(state, updated)
        state = updated
    frequencies = np.array(source.frequencies_hz)
    spectra = [
        monitor.spectrum(frequencies,
                         incident_floor=LIMITS["pulse_absolute_incident_floor_w_m"],
                         relative_floor=LIMITS["pulse_relative_incident_floor"])
        for monitor in monitors
    ]
    a, b = spectra
    # Use the incident reference plane's floor to determine the comparison band.
    usable = a.usable
    if np.count_nonzero(usable) < 5:
        raise RuntimeError("pulse reference did not produce enough usable frequency bins")
    references = np.array([independent_reference(grid, f, 0) for f in frequencies])
    distance = monitors[1].plane_x_m - monitors[0].plane_x_m
    expected_phase = references[:, 0] * distance
    phase_shift = np.angle(b.forward_e_v_m[usable] / a.forward_e_v_m[usable])
    discrete_phase_error = np.full(frequencies.shape, np.nan)
    continuum_phase_error = np.full(frequencies.shape, np.nan)
    discrete_phase_error[usable] = np.angle(np.exp(1j * (phase_shift - expected_phase[usable])))
    continuum_phase_error[usable] = np.angle(
        np.exp(1j * (phase_shift - references[usable, 1] * distance)))
    flux_error = np.abs(b.incident_power_w_m[usable] / a.incident_power_w_m[usable] - 1)
    # Group delay from measured phases alone. The usable bins are
    # contiguous and the calibrated travel distance makes adjacent phase
    # increments less than pi; independently unwrap without using the
    # predicted phase to choose branches.
    if np.any(np.diff(np.flatnonzero(usable)) != 1):
        raise RuntimeError("pulse usable band is not contiguous for phase unwrapping")
    if np.any(np.abs(np.diff(expected_phase[usable])) >= math.pi):
        raise RuntimeError("frequency sampling is too coarse for an unambiguous delay")
    unwrapped_phase = np.unwrap(phase_shift)
    omega = 2 * math.pi * frequencies[usable]
    weights = np.sqrt(a.incident_power_w_m[usable] / a.incident_power_w_m[usable].max())
    normalized_omega = omega / (2 * math.pi * frequency)
    delay = np.polyfit(normalized_omega, unwrapped_phase, 1, w=weights)[0] / (2 * math.pi * frequency)
    delay_discrete = np.polyfit(normalized_omega, expected_phase[usable], 1, w=weights)[0] / (2 * math.pi * frequency)
    delay_center = distance / independent_reference(grid, frequency, 0)[3]
    delay_continuum = distance / C0

    # Independent time-domain pulse arrival measure: first moment of raw
    # signed colocated power. Compare against the source-spectrum weighted
    # discrete group delay (the collocation factors are real and positive).
    centroids = []
    for monitor in monitors:
        power = monitor.instantaneous_power_w_m
        if power.sum() <= 0:
            raise RuntimeError("pulse plane did not receive positive integrated flux")
        centroids.append(float(np.sum(monitor.times_s * power) / power.sum()))
    centroid_delay = centroids[1] - centroids[0]
    weights_squared = np.array([
        tone["amplitude_real_v_m"]**2 + tone["amplitude_imag_v_m"]**2
        for tone in source.resolved_config()["tones"]
    ])
    weights_squared *= (np.cos(references[:, 0] * grid.dx / 2)
                        * np.cos(math.pi * frequencies * grid.dt))
    centroid_reference = float(np.average(distance / references[:, 3], weights=weights_squared))
    # Use the reference usable bins, regardless of monitor B's own threshold.
    reflection = max(float(np.max(s.reflected_power_w_m[usable] / s.incident_power_w_m[usable]))
                     for s in spectra)
    errors = {
        "two_plane_flux_relative_max": float(np.max(flux_error)),
        "phase_discrete_rad_max": float(np.max(np.abs(discrete_phase_error[usable]))),
        "phase_continuum_rad_max": float(np.max(np.abs(continuum_phase_error[usable]))),
        "reflected_fraction_max": reflection,
        "delay_discrete_relative": _relative(delay, delay_discrete),
        "centroid_discrete_relative": _relative(centroid_delay, centroid_reference),
        "delay_continuum_relative": _relative(delay, delay_continuum),
    }
    passed = bool(all((
        np.all(b.usable[usable]),
        errors["two_plane_flux_relative_max"] <= LIMITS["pulse_flux_relative"],
        errors["phase_discrete_rad_max"] <= LIMITS["pulse_phase_rad"],
        errors["reflected_fraction_max"] <= LIMITS["pulse_reflected_fraction"],
        errors["delay_discrete_relative"] <= LIMITS["pulse_discrete_delay_relative"],
        errors["centroid_discrete_relative"] <= LIMITS["pulse_discrete_centroid_relative"],
        errors["delay_continuum_relative"] <= LIMITS["pulse_continuum_delay_relative"],
    )))
    return {
        "config": {"grid": asdict(grid), "source": source.resolved_config(),
                   "monitor_x_indices": [m.x_index for m in monitors], "steps": steps,
                   "initial_state": "exact zero", "source_delay_s": 12 / frequency,
                   "minimum_wrap_steps": minimum_wrap_steps,
                   "pulse_recurrence_s": 1 / (frequencies[1] - frequencies[0])},
        "delay_s": float(delay), "delay_discrete_band_s": float(delay_discrete),
        "delay_discrete_center_s": float(delay_center), "delay_continuum_s": float(delay_continuum),
        "power_centroid_times_s": centroids, "power_centroid_delay_s": centroid_delay,
        "power_centroid_discrete_reference_s": centroid_reference,
        "raw_spectrum": [
            {"frequency_hz": float(f), "usable": bool(usable[i]),
             "incident_w_m": [float(s.incident_power_w_m[i]) for s in spectra],
             "reflected_w_m": [float(s.reflected_power_w_m[i]) for s in spectra],
             "collocated_w_m": [float(s.collocated_power_w_m[i]) for s in spectra],
             "forward_e_v_m": [[float(s.forward_e_v_m[i].real), float(s.forward_e_v_m[i].imag)]
                               for s in spectra],
             "phase_discrete_error_rad": float(discrete_phase_error[i]) if usable[i] else None,
             "phase_continuum_error_rad": float(continuum_phase_error[i]) if usable[i] else None}
            for i, f in enumerate(frequencies)
        ],
        "errors": errors, "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision, dirty = None, None
    report = {
        "software_revision": revision, "working_tree_dirty": dirty, "numpy_version": np.__version__,
        "limits": LIMITS, "tone": {}, "pulse": {},
    }
    for polarization in ("TM_z", "TE_z"):
        for oblique in (False, True):
            report["tone"][f"{polarization}_{'oblique' if oblique else 'normal'}"] = tone_calibration(
                polarization, oblique=oblique)
        report["pulse"][polarization] = pulse_calibration(polarization)
    report["passed"] = all(r["passed"] for group in ("tone", "pulse") for r in report[group].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"source calibration passed={report['passed']}; report={args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
