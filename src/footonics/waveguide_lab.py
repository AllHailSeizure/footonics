"""Reproducible guided-mode and port laboratory.

Run: python -m footonics.waveguide_lab --output guide-lab.json
Numerical results are separate from acceptance, raw calibrated phasors and
signed flux are explicit. No material dispersion or full-vector 3D claim.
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
from .reference.coupled import coupled_supermode_betas
from .reference.slab import slab_modes
from .waveguide import solve_modes
from .waveguide_device import ideal_coupler_scan
from .waveguide_ports import (
    discrete_guide_basis,
    guide_permittivity,
    GuidedSource,
    GuidedMonitor,
    calibrated_modal_transfer,
)


@dataclass(frozen=True)
class LabConfig:
    wavelength_m: float = 1.55e-6
    cells_per_wavelength: int = 32
    core_width_wavelengths: float = 0.875
    cladding_wavelengths: int = 3
    n_core: float = 1.5
    n_clad: float = 1.0
    polarization: str = "TM_z"
    order: int = 0

    def __post_init__(self):
        if (
            not isinstance(self.cells_per_wavelength, int)
            or isinstance(self.cells_per_wavelength, bool)
            or self.cells_per_wavelength < 16
            or self.cells_per_wavelength % 8
        ):
            raise ValueError(
                "cells_per_wavelength must be a multiple of 8, at least 16"
            )
        if (
            not isinstance(self.cladding_wavelengths, int)
            or self.cladding_wavelengths < 1
        ):
            raise ValueError("cladding_wavelengths must be positive integer")
        if self.polarization not in ("TM_z", "TE_z"):
            raise ValueError("polarization must be TM_z or TE_z")
        if (
            not all(
                math.isfinite(v) and v > 0
                for v in (
                    self.wavelength_m,
                    self.core_width_wavelengths,
                    self.n_core,
                    self.n_clad,
                )
            )
            or not 1 <= self.n_clad < self.n_core
        ):
            raise ValueError("invalid physical guide dimensions or indices")
        w = self.core_width_wavelengths * self.cells_per_wavelength
        if w < 1 or abs(w - round(w)) > 1e-10:
            raise ValueError("core width must align to the transverse cell grid")
        if (
            not isinstance(self.order, int)
            or isinstance(self.order, bool)
            or self.order < 0
        ):
            raise ValueError("mode order must be nonnegative integer")


def _complex(value):
    a = np.asarray(value)
    return {"real": a.real.tolist(), "imag": a.imag.tolist()}


def _source_provenance():
    root = Path(__file__).resolve().parent
    names = (
        "waveguide_lab.py",
        "waveguide.py",
        "waveguide_ports.py",
        "waveguide_device.py",
        "reference/slab.py",
        "reference/coupled.py",
        "fdtd/yee.py",
    )
    return {
        "package_version": metadata.version("footonics"),
        "source_sha256": {
            n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names
        },
        "numpy_version": np.__version__,
    }


def _centroid(times, powers):
    # Raw signed flux is not modal-projected. A complete almost-unidirectional
    # packet is required to assign a meaningful energy-weighted arrival time.
    p = np.asarray(powers)
    t = np.asarray(times)
    total = float(np.sum(p))
    positive = float(np.sum(np.maximum(p, 0)))
    if not math.isfinite(total) or total <= 0 or positive <= 0:
        raise ValueError("nonpositive integrated reference flux")
    n = max(1, len(p) // 20)
    endpoint = float((np.sum(abs(p[:n])) + np.sum(abs(p[-n:]))) / positive)
    return {
        "centroid_s": float(np.sum(t * p) / total),
        "negative_fraction": float(np.sum(np.maximum(-p, 0)) / positive),
        "endpoint_fraction": endpoint,
        "signed_energy_j_per_m": float(total * (t[1] - t[0])),
    }


def straight_lab(config=LabConfig()):
    """Zero-start guided burst, independently measured raw and modal delays."""
    r = config.cells_per_wavelength
    wl = config.wavelength_m
    f = C0 / wl
    dx = wl / r
    c = config.cladding_wavelengths * r
    w = round(config.core_width_wavelengths * r)
    er = np.r_[
        np.full(c, config.n_clad**2),
        np.full(w, config.n_core**2),
        np.full(c, config.n_clad**2),
    ]
    nx = 10 * r
    g = Grid2D(nx, len(er), dx, dx, 1 / (f * round(2.8 * r)))
    solver = Yee2D(
        g, config.polarization, guide_permittivity(g, config.polarization, er)
    )
    central = discrete_guide_basis(g, config.polarization, er, f)
    central.select(config.order)
    cont = slab_modes(
        config.n_clad, config.n_core, config.n_clad, w * dx, f, config.polarization
    )
    spatial = solve_modes(er, dx, f, config.polarization)
    source = GuidedSource.pulse(
        solver,
        er,
        order=config.order,
        frequency_hz=f,
        sigma_hz=0.03 * f,
        delay_s=32 / f,
        start=r,
        stop=nx - r,
        tones=41,
    )
    a = GuidedMonitor(solver, central, 2 * r)
    b = GuidedMonitor(solver, central, 6 * r)
    state = solver.initial_state()
    for _ in range(round(72 / (f * g.dt))):
        nxt = source.step(solver, state)
        a.record(state, nxt)
        b.record(state, nxt)
        state = nxt
    times = a.times_s
    pa = a.instantaneous_power_w_m
    pb = b.instantaneous_power_w_m
    ma = _centroid(times, pa)
    mb = _centroid(times, pb)
    delay_time = mb["centroid_s"] - ma["centroid_s"]
    # Exact frequencies from the source's spectral bin spacing. Relative
    # phase between same-frequency physical ports cancels common mode gauge;
    # no reconstruction of unaligned absolute modal phases.
    freqs = f * (1 + 0.009 * np.arange(-3, 4))
    bases = [
        discrete_guide_basis(g, config.polarization, er, float(fi)) for fi in freqs
    ]
    refs = [a.spectrum(bs) for bs in bases]
    outs = [b.spectrum(bs) for bs in bases]
    idx = [q.mode_orders.index(config.order) for q in refs]
    peak = max(float(q.forward_power_w_m[j]) for q, j in zip(refs, idx))
    transfer = [
        calibrated_modal_transfer(
            q,
            z,
            config.order,
            incident_floor_w_m=1e-5,
            reference_band_peak_w_m=peak,
            relative_floor=1e-6,
            measurement="pulse",
        )
        for q, z in zip(refs, outs)
    ]
    if not all(t.usable for t in transfer):
        raise ValueError("delay measurement band below independent reference floor")
    coeff = np.array([t.amplitude for t in transfer])
    phase = np.unwrap(np.angle(coeff))
    betas = np.array([bs.select(config.order).beta_rad_m for bs in bases])
    delta_omega = 2 * math.pi * (freqs[4] - freqs[2])
    delay_phase = float((phase[4] - phase[2]) / delta_omega)
    delay_discrete = float(
        (betas[4] - betas[2]) * (b.x_index - a.x_index) * g.dx / delta_omega
    )
    if min(delay_time, delay_phase, delay_discrete) <= 0:
        raise ValueError("nonpositive group delay")
    err_time = abs(delay_time - delay_discrete) / delay_discrete
    err_phase = abs(delay_phase - delay_discrete) / delay_discrete
    grid = {
        "nx": g.nx,
        "ny": g.ny,
        "dx_m": g.dx,
        "dy_m": g.dy,
        "dt_s": g.dt,
        "boundary": g.boundary,
    }
    modes = [
        {
            "order": m.order,
            "beta_rad_m": m.beta_rad_m,
            "effective_index": m.beta_rad_m / (2 * math.pi * f / C0),
            "residual": m.relative_residual,
            "cladding_decay_lengths": list(m.cladding_decay_lengths),
            "fields": {k: _complex(v) for k, v in m.fields.items()},
        }
        for m in central.modes
    ]
    step_count = len(times)
    return {
        "config": asdict(config),
        "grid": grid,
        "material_epsilon_r_cells": er.tolist(),
        "y_vertices_m": (np.arange(g.ny) * dx).tolist(),
        "y_centres_m": ((np.arange(g.ny) + 0.5) * dx).tolist(),
        "field_units": {"E": "V/m", "H": "A/m", "modal_power": "W/m"},
        "field_y_locations": {
            "Ez": "vertex",
            "Hy": "vertex",
            "Ex": "vertex",
            "Hx": "centre",
            "Hz": "centre",
            "Ey": "centre",
        },
        "frequency_hz": f,
        "phasor_convention": "exp(i beta x - i omega t)",
        "boundary": "periodic grid, two-plane TFSF straight-guide reference; no absorbing-boundary scattering claim",
        "source": source.resolved_config(),
        "modes": modes,
        "continuum_modes": [
            {
                "order": m.order,
                "effective_index": m.effective_index,
                "beta_rad_m": m.beta_rad_m,
                "parity": m.parity,
            }
            for m in cont
        ],
        "spatial_pec_modes": [
            {
                "effective_index": m.effective_index,
                "qualification": m.qualification,
                "residual": m.relative_residual,
            }
            for m in (*spatial.guided, *spatial.unresolved)
        ],
        "monitor": {
            "x_m": [a.x_index * dx, b.x_index * dx],
            "samples": step_count,
            "window": "contiguous rectangular; peak phasors, frequency-specific modes",
            "absolute_modal_gauge": "local single-frequency profiles; do not inverse-transform unaligned absolute modal coefficients as an envelope. Same-frequency transfer ratio cancels shared phase gauge.",
            "time_s": times.tolist(),
            "raw_signed_power_a_w_m": pa.tolist(),
            "raw_signed_power_b_w_m": pb.tolist(),
            "raw_arrival_a": ma,
            "raw_arrival_b": mb,
            "frequencies_hz": freqs.tolist(),
            "incident_power_w_m": [
                float(q.forward_power_w_m[j]) for q, j in zip(refs, idx)
            ],
            "local_forward_a": [_complex(q.forward) for q in refs],
            "local_forward_b": [_complex(q.forward) for q in outs],
            "local_backward_a": [_complex(q.backward) for q in refs],
            "local_backward_b": [_complex(q.backward) for q in outs],
            "mode_orders": [list(q.mode_orders) for q in refs],
            "unassigned_raw_signed_a_w_m": [
                q.unassigned_raw_signed_power_w_m for q in refs
            ],
            "unassigned_raw_signed_b_w_m": [
                q.unassigned_raw_signed_power_w_m for q in outs
            ],
            "transmission": _complex(coeff),
            "transfer_phase_rad": phase.tolist(),
            "reference_band_peak_w_m": peak,
            "incident_absolute_floor_w_m": 1e-5,
            "relative_floor": 1e-6,
        },
        "group_delay": {
            "pulse_raw_centroid_s": delay_time,
            "modal_phase_slope_s": delay_phase,
            "discrete_beta_difference_s": delay_discrete,
            "raw_relative_error": err_time,
            "phase_relative_error": err_phase,
            "caveat": "raw finite-band energy centroid vs central phase derivative; not exact for arbitrary dispersive/distorted pulses",
        },
        "acceptance": {
            "delay_relative_gate": 0.02,
            "passed": bool(
                err_time <= 0.02
                and err_phase <= 0.02
                and max(ma["endpoint_fraction"], mb["endpoint_fraction"]) < 0.01
                and max(ma["negative_fraction"], mb["negative_fraction"]) < 0.01
            ),
        },
    }


def _coupler_phase_measurement(rows, dx, plane_count):
    """Fit the relative phase on contiguous Yee planes, without a reference beta.

    Qualified forward Yee modes have 0 < beta*dx < pi, so their relative
    phase advance has magnitude < pi per cell. This is a spatial Nyquist
    bound for this uniform two-forward-mode control, not an assumption about
    the continuum splitting. Longer strides do not satisfy that bound.
    """
    x = np.array([row.distance_m for row in rows], dtype=float)
    expected = dx * np.arange(plane_count)
    result = {
        "status": "unresolved",
        "reason": None,
        "sample_spacing_m": dx,
        "sample_count": len(rows),
        "spatial_nyquist_beta_rad_m": math.pi / dx,
        "max_adjacent_phase_rad": None,
        "phase_fit_rms_rad": None,
        "fitted_split_rad_m": None,
    }
    if len(x) < 2 or len(x) != plane_count or not np.allclose(
        x, expected, rtol=0, atol=dx * 1e-8
    ):
        result["reason"] = "missing contiguous Yee planes (spatial winding unresolved)"
        return result
    even = np.array([row.even for row in rows], dtype=complex)
    odd = np.array([row.odd for row in rows], dtype=complex)
    if (
        not np.isfinite(even).all()
        or not np.isfinite(odd).all()
        or np.any(abs(even) == 0)
        or np.any(abs(odd) == 0)
    ):
        result["reason"] = "invalid or zero supermode phasor"
        return result
    # Each observation contributes a relative phase; a constant modal gauge
    # cancels in the successive increments. No reference beta selects a turn.
    relative = np.angle(even) - np.angle(odd)
    advances = np.angle(np.exp(1j * np.diff(relative)))
    peak = float(max(abs(advances)))
    result["max_adjacent_phase_rad"] = peak
    if peak >= math.pi - 1e-8:
        result["reason"] = "adjacent phase increment at spatial Nyquist limit"
        return result
    phase = np.r_[0.0, np.cumsum(advances)]
    centred_x = x - x.mean()
    centred_phase = phase - phase.mean()
    delta = float(np.dot(centred_x, centred_phase) / np.dot(centred_x, centred_x))
    rms = float(np.sqrt(np.mean((centred_phase - delta * centred_x) ** 2)))
    result["phase_fit_rms_rad"] = rms
    if not math.isfinite(delta) or not 0 < delta < math.pi / dx:
        result["reason"] = "nonpositive or out-of-band measured even/odd splitting"
        return result
    result["status"] = "resolved"
    result["fitted_split_rad_m"] = delta
    return result


def coupled_lab(config=LabConfig()):
    """Independent continuum and actual Yee uniform paired-guide power trace."""
    r = config.cells_per_wavelength
    wl = config.wavelength_m
    f = C0 / wl
    dx = wl / r
    width = 3 * r // 8
    gap = r // 8
    c = 4 * r
    er = np.r_[
        np.full(c, config.n_clad**2),
        np.full(width, config.n_core**2),
        np.full(gap, config.n_clad**2),
        np.full(width, config.n_core**2),
        np.full(c, config.n_clad**2),
    ]
    be, bo = coupled_supermode_betas(
        config.n_clad, config.n_core, width * dx, gap * dx, f, config.polarization
    )
    length = math.pi / (be - bo)
    # Bounded example: refuse a resolution/contrast producing an impractically
    # large sample domain instead of silently changing the intended device.
    if length / wl > 100:
        raise ValueError("example coupling length exceeds 100 wavelengths")
    a = r
    # Probe every cell, rather than nine reference-selected phase positions;
    # the continuum only fixes the size of the device and comparison curve.
    planes = tuple(range(a, a + round(2 * length / dx) + 1))
    nx = planes[-1] + r
    g = Grid2D(nx, len(er), dx, dx, 1 / (f * round(2.8 * r)))
    solver = Yee2D(
        g, config.polarization, guide_permittivity(g, config.polarization, er)
    )
    rows = ideal_coupler_scan(
        solver, er, frequency_hz=f, planes=planes, start=2, stop=nx - 2
    )
    phase_measurement = _coupler_phase_measurement(rows, dx, len(planes))
    delta = phase_measurement["fitted_split_rad_m"]
    measured = None if delta is None else math.pi / delta
    output = []
    for row in rows:
        output.append(
            {
                "distance_m": row.distance_m,
                "bar_fraction": row.bar_power_fraction,
                "cross_fraction": row.cross_power_fraction,
                "continuum_cross_fraction": math.sin((be - bo) * row.distance_m / 2)
                ** 2,
                "guided_power_w_m": row.guided_power_w_m,
                "even": _complex(row.even),
                "odd": _complex(row.odd),
            }
        )
    length_error = None if measured is None else abs(measured - length) / length
    curve_error = max(
        (abs(row["cross_fraction"] - row["continuum_cross_fraction"]) for row in output),
        default=None,
    )
    return {
        "frequency_hz": f,
        "core_width_m": width * dx,
        "gap_m": gap * dx,
        "cladding_m": c * dx,
        "indices": [config.n_clad, config.n_core],
        "grid": {"nx": g.nx, "ny": g.ny, "dx_m": g.dx, "dy_m": g.dy, "dt_s": g.dt},
        "continuum_beta_rad_m": [be, bo],
        "reference_length_m": length,
        "measured_length_m": measured,
        "phase_measurement": phase_measurement,
        "relative_length_error": length_error,
        "cross_fraction_max_error": curve_error,
        "samples": output,
        "scope": "uniform ideal parallel section, localized supermode combinations, not transition loss",
        "acceptance": {
            "length_relative_gate": 0.05,
            "curve_absolute_gate": 0.05,
            "passed": bool(
                length_error is not None
                and curve_error is not None
                and length_error <= 0.05
                and curve_error <= 0.05
            ),
        },
    }


def run_lab(config=LabConfig()):
    straight = straight_lab(config)
    coupled = coupled_lab(config)
    return {
        "schema": "footonics.guide-lab.v1",
        "provenance": _source_provenance(),
        "straight": straight,
        "coupled": coupled,
        "passed": straight["acceptance"]["passed"] and coupled["acceptance"]["passed"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--polarization", choices=("TM_z", "TE_z"), default="TM_z")
    p.add_argument("--mode-order", type=int, default=0)
    p.add_argument("--cpw", type=int, default=32)
    p.add_argument("--wavelength-m", type=float, default=1.55e-6)
    p.add_argument("--core-width-wavelengths", type=float, default=0.875)
    p.add_argument("--cladding-wavelengths", type=int, default=3)
    p.add_argument("--n-core", type=float, default=1.5)
    p.add_argument("--n-clad", type=float, default=1.0)
    a = p.parse_args()
    config = LabConfig(
        a.wavelength_m,
        a.cpw,
        a.core_width_wavelengths,
        a.cladding_wavelengths,
        a.n_core,
        a.n_clad,
        a.polarization,
        a.mode_order,
    )
    report = run_lab(config)
    data = json.dumps(report, indent=2, allow_nan=False)
    if a.output is not None:
        a.output.write_text(data + "\n", encoding="utf-8")
    else:
        print(data)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
