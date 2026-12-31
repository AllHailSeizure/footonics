"""Physical time-division pulse-slot experiment in a straight 2D Yee guide.

Two identified coherent packets use one guided mode and one physical guide.
The source is a scheduled sum of individually solved directional tones;
receiver timing gates are fixed from an independent continuum delay, never
fitted to the observed output. No electro-optic switch or BER is modelled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

from .fdtd import C0, Grid2D, Yee2D
from .receiver import Channel, SpectralGrid, compare_waveforms, receive_modal_band
from .reference.slab import slab_modes
from .waveguide_ports import GuidedMonitor, GuidedSource, guide_permittivity


@dataclass(frozen=True)
class TDMConfig:
    """Grid resolution and polarization for the fixed physical benchmark.

    Geometry and source timing are expressed relative to the vacuum carrier
    wavelength and period. Both polarizations use the bound fundamental mode.
    """

    cells_per_wavelength: int = 24
    polarization: str = "TM_z"
    wavelength_m: float = 1.55e-6

    def __post_init__(self):
        if (
            isinstance(self.cells_per_wavelength, bool)
            or not isinstance(self.cells_per_wavelength, int)
            or self.cells_per_wavelength < 16
            or self.cells_per_wavelength % 8
        ):
            raise ValueError(
                "cells_per_wavelength must be a multiple of 8, at least 16"
            )
        if self.polarization not in ("TM_z", "TE_z"):
            raise ValueError("unsupported polarization")
        if not math.isfinite(self.wavelength_m) or self.wavelength_m <= 0:
            raise ValueError("positive finite wavelength required")


# Predeclared experimental controls, in carrier cycles.
_PERIOD = 96
_FIRST = 24
_SEPARATED = 32
_COMPRESSED = 12
_SIGMA = 0.025
_HALF_TONES = 15
_ENVELOPE_SAMPLES = 3072


def _complex(a):
    v = np.asarray(a)
    return {"real": v.real.tolist(), "imag": v.imag.tolist()}


def _moments(t, power, dt):
    """Energy-weighted moments of a complete, nonnegative pulse envelope."""
    p = np.asarray(power)
    if p.shape != t.shape or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("positive finite envelope power samples required")
    total = float(np.sum(p))
    if total <= 0:
        raise ValueError("nonpositive pulse energy")
    mean = float(np.sum(t * p) / total)
    width = float(np.sqrt(np.sum((t - mean) ** 2 * p) / total))
    n = max(1, len(p) // 20)
    return {
        "energy_j_m": total * dt,
        "centroid_s": mean,
        "rms_duration_s": width,
        "endpoint_energy_fraction": float((p[:n].sum() + p[-n:].sum()) / total),
    }


def _gated_energies(t, power, cut_s, dt):
    if not t[0] < cut_s < t[-1]:
        raise ValueError("gate midpoint must lie within observation")
    early = t < cut_s
    return np.array([np.sum(power[early]), np.sum(power[~early])]) * dt


def _raw_flux_stats(t, p, dt):
    """Signed Poynting moments; not interpreted as a directional modal power."""
    total = float(np.sum(p))
    positive = float(np.sum(np.maximum(p, 0.0)))
    if total <= 0 or positive <= 0:
        raise ValueError("nonpositive integrated raw flux")
    n = max(1, len(p) // 20)
    return {
        "signed_energy_j_m": total * dt,
        "centroid_s": float(np.sum(t * p) / total),
        "negative_fraction": float(np.sum(np.maximum(-p, 0.0)) / positive),
        "endpoint_fraction": float((abs(p[:n]).sum() + abs(p[-n:]).sum()) / positive),
    }


def _run(solver, er, grid, coefficients, start, stop, planes, steps):
    """Actual zero-initialized Yee steps; raw field/power traces and DFT ports."""
    source = GuidedSource(
        solver,
        er,
        order=0,
        frequencies_hz=grid.frequencies_hz,
        amplitudes=coefficients,
        start=start,
        stop=stop,
    )
    center = source.bases[len(source.bases) // 2]
    monitors = [GuidedMonitor(solver, center, plane) for plane in planes]
    # Separate point-field traces from the full transverse flux integration.
    e, h, sign = ("Ez", "Hy", -1) if solver.polarization == "TM_z" else ("Ey", "Hz", 1)
    y = solver.grid.ny // 2
    traces = np.empty((2, 2, steps))
    state = solver.initial_state()
    if any(np.any(v) for v in state.fields.values()):
        raise ValueError("TDM experiment requires zero initial fields")
    for n in range(steps):
        nxt = source.step(solver, state)
        for j, monitor in enumerate(monitors):
            monitor.record(state, nxt)
            x = monitor.x_index
            traces[j, 0, n] = state.fields[e][x, y]
            traces[j, 1, n] = (
                sign
                * 0.25
                * sum(s.fields[h][i, y] for s in (state, nxt) for i in (x - 1, x))
            )
        state = nxt
    result = []
    for j, monitor in enumerate(monitors):
        x = monitor.x_index * solver.grid.dx
        spectra = [monitor.spectrum(b) for b in source.bases]
        band = receive_modal_band(
            Channel("tdm-shared", ("input", "output")[j], solver.polarization, 0, x),
            source.bases,
            spectra,
            window_start_s=float(monitor.times_s[0]),
            window_steps=len(monitor.times_s),
        )
        raw_power = monitor.instantaneous_power_w_m
        raw_times = monitor.times_s
        times, envelope = band.envelope(_ENVELOPE_SAMPLES)
        power = abs(envelope) ** 2
        dt_env = grid.period_s / len(times)
        indices = [s.mode_orders.index(0) for s in spectra]
        backward_power = sum(
            float(s.backward_power_w_m[i]) for s, i in zip(spectra, indices)
        )
        colocation = np.array(
            [
                math.cos(m.beta_rad_m * solver.grid.dx / 2)
                * math.cos(math.pi * m.frequency_hz * solver.grid.dt)
                for m in source.modes
            ]
        )
        raw_modal_energy = float(
            np.sum(
                colocation
                * np.array(
                    [
                        s.forward_power_w_m[i] - s.backward_power_w_m[i]
                        for s, i in zip(spectra, indices)
                    ]
                )
            )
            * grid.period_s
        )
        if not math.isfinite(raw_modal_energy) or raw_modal_energy <= 0:
            raise ValueError("nonpositive signed modal energy")
        other_mode_power = sum(
            float(
                np.sum(np.delete(s.forward_power_w_m, i))
                + np.sum(np.delete(s.backward_power_w_m, i))
            )
            for s, i in zip(spectra, indices)
        )
        result.append(
            {
                "x_m": x,
                "modal_coefficients_sqrt_w_m": band.amplitudes_sqrt_w_m,
                "modal_phase_gauge": band.phase_gauge,
                "raw_forward_coefficients_sqrt_w_m": np.array(
                    [s.forward[i] for s, i in zip(spectra, indices)]
                ),
                "raw_backward_coefficients_sqrt_w_m": np.array(
                    [s.backward[i] for s, i in zip(spectra, indices)]
                ),
                "raw_signed_spectral_power_w_m": np.array(
                    [s.raw_signed_power_w_m for s in spectra]
                ),
                "unassigned_raw_signed_spectral_power_w_m": np.array(
                    [s.unassigned_raw_signed_power_w_m for s in spectra]
                ),
                "source_beta_rad_m": np.array([m.beta_rad_m for m in source.modes]),
                "window_leakage_bound": band.window_leakage_bound,
                "window_start_s": band.window_start_s,
                "window_steps": band.window_steps,
                "window_dt_s": band.window_dt_s,
                "period_energy_j_m": band.period_energy_j_m,
                "backward_mode_energy_j_m": backward_power * grid.period_s,
                "other_guided_energy_j_m": other_mode_power * grid.period_s,
                "envelope_times_s": times,
                "envelope_sqrt_w_m": envelope,
                "envelope_power_w_m": power,
                "moments": _moments(times, power, dt_env),
                "raw_times_s": raw_times,
                "raw_signed_flux_w_m": raw_power,
                "raw_moments": _raw_flux_stats(raw_times, raw_power, solver.grid.dt),
                "raw_modal_collocated_energy_j_m": raw_modal_energy,
                "raw_vs_modal_relative_error": abs(
                    float(np.sum(raw_power) * solver.grid.dt) / raw_modal_energy - 1
                ),
                "field_y_index": y,
                "raw_electric_component": e,
                "raw_signed_magnetic_component": h,
                "raw_electric_v_m": traces[j, 0],
                "raw_signed_magnetic_a_m": traces[j, 1],
            }
        )
    return result


def _continuum_beta(frequency, width, polarization):
    return slab_modes(1.0, 1.5, 1.0, width, float(frequency), polarization)[
        0
    ].beta_rad_m


def _continuum_reference(grid, coefficients, beta, distance):
    """Independent direct Fourier sum, using continuum slab roots (no FFT)."""
    t = grid.times_s(_ENVELOPE_SAMPLES)
    a = coefficients * np.exp(1j * beta * distance)
    envelope = (
        np.exp(-2j * np.pi * t[:, None] * (grid.frequencies_hz - grid.carrier_hz)) @ a
    )
    return {
        "envelope_times_s": t,
        "envelope_sqrt_w_m": envelope,
        "moments": _moments(t, abs(envelope) ** 2, grid.period_s / len(t)),
    }


def _slot_delay(run, reference, grid):
    a, b = run
    continuum = (
        reference[1]["moments"]["centroid_s"] - reference[0]["moments"]["centroid_s"]
    )
    measured = b["moments"]["centroid_s"] - a["moments"]["centroid_s"]
    raw = b["raw_moments"]["centroid_s"] - a["raw_moments"]["centroid_s"]
    floor = float(np.max(abs(a["modal_coefficients_sqrt_w_m"]) ** 2)) * 1e-6
    phase = compare_waveforms(
        grid,
        a["modal_coefficients_sqrt_w_m"],
        b["modal_coefficients_sqrt_w_m"],
        floor_w_m=floor,
    )
    if continuum <= 0:
        raise ValueError("nonpositive independent reference delay")
    input_energy = a["period_energy_j_m"]
    output_energy = b["period_energy_j_m"]
    if not all(math.isfinite(e) and e > 0 for e in (input_energy, output_energy)):
        raise ValueError("positive finite isolated modal energies required")
    return {
        "continuum_centroid_s": continuum,
        "modal_centroid_s": measured,
        "raw_signed_flux_centroid_s": raw,
        "modal_phase_slope_s": phase["delay_s"],
        "phase_distortion": phase["normalized_distortion"],
        "phase_floor_w_m": floor,
        "phase_usable_bins": phase["usable_bins"],
        "phase_launch_usable_power_fraction": phase["launch_usable_power_fraction"],
        "phase_received_usable_power_fraction": phase["received_usable_power_fraction"],
        "modal_relative_error": abs(measured - continuum) / continuum,
        "raw_relative_error": abs(raw - continuum) / continuum,
        "phase_relative_error": abs(phase["delay_s"] - continuum) / continuum,
        "input_rms_duration_s": a["moments"]["rms_duration_s"],
        "output_rms_duration_s": b["moments"]["rms_duration_s"],
        "continuum_input_rms_duration_s": reference[0]["moments"]["rms_duration_s"],
        "continuum_output_rms_duration_s": reference[1]["moments"]["rms_duration_s"],
        "output_rms_relative_error": abs(
            b["moments"]["rms_duration_s"] / reference[1]["moments"]["rms_duration_s"]
            - 1
        ),
        "broadening_ratio": b["moments"]["rms_duration_s"]
        / a["moments"]["rms_duration_s"],
        "energy_output_input_ratio": output_energy / input_energy,
    }


def _case(separation, runs, references, grid, source_coefficients, gate_delay):
    pulses = runs[:2]
    combined = runs[2]
    t = combined[0]["envelope_times_s"]
    dt = grid.period_s / len(t)
    cut = [(_FIRST + separation / 2) / grid.carrier_hz + d for d in gate_delay]
    energy = [
        [_gated_energies(t, run[j]["envelope_power_w_m"], cut[j], dt) for j in range(2)]
        for run in runs
    ]
    delay = [_slot_delay(run, ref, grid) for run, ref in zip(pulses, references)]
    launch = np.array([run[0]["period_energy_j_m"] for run in pulses])
    theoretical = np.array(
        [np.sum(abs(x) ** 2) * grid.period_s for x in source_coefficients]
    )
    recovered = energy[2][1]
    leak = np.array(
        [energy[0][1][1] / energy[0][1][0], energy[1][1][0] / energy[1][1][1]]
    )
    ref_gate = [
        _gated_energies(t, abs(ref[1]["envelope_sqrt_w_m"]) ** 2, cut[1], dt)
        for ref in references
    ]
    reference_leak = np.array(
        [ref_gate[0][1] / ref_gate[0][0], ref_gate[1][0] / ref_gate[1][1]]
    )
    output_residual = combined[1]["modal_coefficients_sqrt_w_m"] - (
        pulses[0][1]["modal_coefficients_sqrt_w_m"]
        + pulses[1][1]["modal_coefficients_sqrt_w_m"]
    )
    linear_error = float(
        np.linalg.norm(output_residual)
        / np.linalg.norm(combined[1]["modal_coefficients_sqrt_w_m"])
    )
    gate_cross_term = recovered - energy[0][1] - energy[1][1]
    fwhm_cycles = math.sqrt(math.log(2)) / (math.pi * _SIGMA)
    guard = (separation - fwhm_cycles) / grid.carrier_hz
    return {
        "slot_ids": ["slot-a", "slot-b"],
        "source_center_s": np.array([_FIRST, _FIRST + separation]) / grid.carrier_hz,
        "nominal_gaussian_power_fwhm_s": fwhm_cycles / grid.carrier_hz,
        "guard_interval_s": guard,
        "gate_midpoint_s": cut,
        "isolated_launch_energy_j_m": launch,
        "theoretical_launch_energy_j_m": theoretical,
        "actual_combined_output_slot_energy_j_m": recovered,
        "output_slot_energy_ratio": recovered / launch,
        "launch_energy_relative_error": abs(launch / theoretical - 1),
        "isolated_adjacent_leakage_ratio": leak,
        "isolated_adjacent_leakage_db": 10 * np.log10(leak),
        "continuum_adjacent_leakage_ratio": reference_leak,
        "coherent_cross_term_j_m": gate_cross_term,
        "output_complex_linearity_relative_error": linear_error,
        "isolated_delay": delay,
        "isolated_gate_energies_j_m": energy[:2],
        "combined_gate_energies_j_m": energy[2],
    }


def _acceptance(cases, measurements):
    """Reduce measured cases to the published acceptance gates."""
    sep, comp = cases["separated"], cases["compressed"]
    # Independent field observations must cover a whole finite packet period.
    # Fail rather than treating clipped/wrapped bursts as successful recovery.
    all_ports = [p for run in measurements.values() for p in run]
    coverage = max(p["moments"]["endpoint_energy_fraction"] for p in all_ports)
    raw_coverage = max(p["raw_moments"]["endpoint_fraction"] for p in all_ports)
    negative = max(p["raw_moments"]["negative_fraction"] for p in all_ports)
    raw_balance = max(p["raw_vs_modal_relative_error"] for p in all_ports)
    unwanted = max(
        (p["other_guided_energy_j_m"] + p["backward_mode_energy_j_m"])
        / p["period_energy_j_m"]
        for p in all_ports
    )
    leakage = max(p["window_leakage_bound"] for p in all_ports)
    launch_error = max(
        float(np.max(c["launch_energy_relative_error"])) for c in cases.values()
    )
    recovery_error = float(np.max(abs(sep["output_slot_energy_ratio"] - 1)))
    # Full-period isolated energy (not a combined coherent timing gate).
    isolated_energy_error = max(
        abs(d["energy_output_input_ratio"] - 1)
        for c in cases.values()
        for d in c["isolated_delay"]
    )
    delay_error = max(
        max(
            d["modal_relative_error"],
            d["raw_relative_error"],
            d["phase_relative_error"],
        )
        for c in cases.values()
        for d in c["isolated_delay"]
    )
    phase_coverage = min(
        min(
            d["phase_launch_usable_power_fraction"],
            d["phase_received_usable_power_fraction"],
        )
        for c in cases.values()
        for d in c["isolated_delay"]
    )
    linear = max(c["output_complex_linearity_relative_error"] for c in cases.values())
    sep_leak = float(np.max(sep["isolated_adjacent_leakage_db"]))
    compressed_leak = float(np.max(comp["isolated_adjacent_leakage_db"]))
    gates = {
        "separated_energy_relative_error": recovery_error <= 0.02,
        "isolated_energy_conservation": isolated_energy_error <= 0.02,
        "separated_adjacent_leakage": sep_leak <= -20,
        "independent_delay_relative_error": delay_error <= 0.02,
        "guard_degradation": compressed_leak > -20 and compressed_leak > sep_leak,
        "independent_source_energy": launch_error <= 0.02,
        "complete_observation": coverage < 0.01
        and raw_coverage < 0.01
        and negative < 0.01,
        "orthogonal_tone_window": leakage <= 1e-3,
        "phase_fit_usable_band": phase_coverage >= 0.99,
        "coherent_complex_superposition": linear <= 0.02,
        "raw_flux_calibration": raw_balance <= 0.02 and unwanted <= 0.01,
    }
    return {
        "gates": gates,
        "passed": all(gates.values()),
        "separated_energy_relative_error": recovery_error,
        "max_isolated_energy_relative_error": isolated_energy_error,
        "separated_max_leakage_db": sep_leak,
        "compressed_max_leakage_db": compressed_leak,
        "max_delay_relative_error": delay_error,
        "min_phase_fit_usable_power_fraction": phase_coverage,
        "max_launch_energy_relative_error": launch_error,
        "max_endpoint_energy_fraction": coverage,
        "max_raw_endpoint_fraction": raw_coverage,
        "max_raw_negative_fraction": negative,
        "max_window_leakage_bound": leakage,
        "max_complex_superposition_error": linear,
        "max_raw_vs_modal_collocated_energy_error": raw_balance,
        "max_unwanted_guided_energy_fraction": unwanted,
    }


def run_tdm(config=TDMConfig(), *, raw_arrays=False):
    """Run both predeclared separations and return actual physical measurements.

    The five zero-start runs (common isolated A, isolated B for each
    separation, and each simultaneous A+B) are independent electromagnetic
    simulations. By default the report is JSON-safe, with complex arrays encoded
    as labeled real/imaginary lists. Set raw_arrays=True to retain NumPy arrays
    for further scientific analysis. The two-plane TFSF guide is periodic, not a finite-device
    PML test. No pulse energy is obtained by adding powers of coherent slots.
    """
    r = config.cells_per_wavelength
    f = C0 / config.wavelength_m
    dx = config.wavelength_m / r
    w, clad = 3 * r // 8, 2 * r
    er = np.r_[np.ones(clad), np.full(w, 2.25), np.ones(clad)]
    steps_per_cycle = round(2.8 * r)
    g = Grid2D(8 * r, len(er), dx, dx, 1 / (f * steps_per_cycle))
    solver = Yee2D(
        g, config.polarization, guide_permittivity(g, config.polarization, er)
    )
    grid = SpectralGrid(f * (1 + np.arange(-_HALF_TONES, _HALF_TONES + 1) / _PERIOD))
    start, stop, planes = r, 7 * r, (2 * r, 6 * r)
    steps = _PERIOD * steps_per_cycle
    beta = np.array(
        [_continuum_beta(fi, w * dx, config.polarization) for fi in grid.frequencies_hz]
    )
    # Independent central group delay at the two physical monitor planes.
    df = f * 1e-4
    dbdf = (
        _continuum_beta(f + df, w * dx, config.polarization)
        - _continuum_beta(f - df, w * dx, config.polarization)
    ) / (2 * df)
    distance = np.array(planes) * dx - start * dx
    gate_delay = distance * dbdf / (2 * math.pi)
    weights = np.exp(-0.5 * ((grid.frequencies_hz - f) / (_SIGMA * f)) ** 2)
    weights /= weights.sum()

    def coefficients(center, amplitude):
        return (
            amplitude * weights * np.exp(2j * np.pi * grid.frequencies_hz * center / f)
        )

    def execute(a):
        return _run(solver, er, grid, a, start, stop, planes, steps)

    def reference(a):
        return [_continuum_reference(grid, a, beta, d) for d in distance]

    a = coefficients(_FIRST, 1.0)
    run_a, ref_a = execute(a), reference(a)
    cases, measurements, independent = {}, {"a": run_a}, {"a": ref_a}
    for name, separation in (("separated", _SEPARATED), ("compressed", _COMPRESSED)):
        b = coefficients(_FIRST + separation, 0.75 * np.exp(0.6j))
        run_b, both = execute(b), execute(a + b)
        ref_b = reference(b)
        cases[name] = _case(
            separation, [run_a, run_b, both], [ref_a, ref_b], grid, [a, b], gate_delay
        )
        measurements[name + "_b"] = run_b
        measurements[name + "_combined"] = both
        independent[name + "_b"] = ref_b
    report = {
        "schema": "footonics.tdm.v1",
        "provenance": _source_provenance(),
        "scope": "zero-start 2D lossless nondispersive straight guide; coherent scheduled sources, no switch/nonlinearity/BER",
        "config": asdict(config),
        "physical": {
            "carrier_hz": f,
            "phasor_convention": "exp(i beta x - i omega t)",
            "modal_amplitude_units": "sqrt(W/m)",
            "energy_units": "J/m",
            "coherence": "phase-locked coherent fields; powers are not summed for overlap",
            "window": "one complete commensurate tone period, contiguous rectangular Yee samples",
            "epsilon_r_cells": er,
            "grid": {
                "nx": g.nx,
                "ny": g.ny,
                "dx_m": g.dx,
                "dy_m": g.dy,
                "dt_s": g.dt,
                "boundary": g.boundary,
            },
            "source_planes_m": np.array([start, stop]) * dx,
            "monitor_planes_m": np.array(planes) * dx,
            "observation_steps": steps,
            "period_s": grid.period_s,
            "frequencies_hz": grid.frequencies_hz,
            "tone_amplitude_sigma_hz": _SIGMA * f,
            "canonical_launch_slot_a_sqrt_w_m": a,
            "canonical_launch_slot_b_separated_sqrt_w_m": coefficients(
                _FIRST + _SEPARATED, 0.75 * np.exp(0.6j)
            ),
            "canonical_launch_slot_b_compressed_sqrt_w_m": coefficients(
                _FIRST + _COMPRESSED, 0.75 * np.exp(0.6j)
            ),
            "continuum_beta_rad_m": beta,
            "continuum_gate_delay_s": gate_delay,
        },
        "cases": cases,
        "actual_runs": measurements,
        "continuum_runs": independent,
        "acceptance": _acceptance(cases, measurements),
    }

    return report if raw_arrays else json_ready(report)


def json_ready(value):
    """Export real arrays and labeled complex pairs without nonfinite values."""
    if isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise ValueError("nonfinite TDM report array")
        return _complex(value) if np.iscomplexobj(value) else value.tolist()
    if isinstance(value, (list, tuple)):
        return [json_ready(x) for x in value]
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("nonfinite TDM report coefficient")
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite TDM report scalar")
    return value


def _source_provenance():
    root = Path(__file__).resolve().parent
    names = (
        "tdm.py",
        "waveguide_ports.py",
        "receiver.py",
        "reference/slab.py",
        "fdtd/yee.py",
    )
    return {
        "package_version": metadata.version("footonics"),
        "numpy_version": np.__version__,
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in names
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpw", type=int, default=24)
    parser.add_argument("--polarization", choices=("TM_z", "TE_z"), default="TM_z")
    parser.add_argument("--wavelength-m", type=float, default=1.55e-6)
    args = parser.parse_args()
    report = run_tdm(TDMConfig(args.cpw, args.polarization, args.wavelength_m))
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready(report["acceptance"]), indent=2))
    return 0 if report["acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
