"""Finite two-rail wavelength-division directional coupler.

The symmetric graded gap is a physical, grid-aligned dielectric geometry. Each
uniform lead has two independent unit-power even/odd Yee eigenmodes. The
localized bar/drop port coordinates are their unitary sum/difference at the
declared planes, after anchoring both to the same physical lower lobe. The
spatial flux localization is measured, not assumed. A straight-lead splitter
is not a claim of infinitely isolated rails.

A CW experiment starts from zero, smoothly ramps real incident fields and
records two disjoint, orthogonal windows after settling. Every output is a
measured Maxwell solution, not a supermode beat-law substitution. The latter
is only a predeclared, independent continuum design reference.
"""

from dataclasses import dataclass
import math

import numpy as np

from .fdtd import C0, Grid2D, Yee2D
from .fdtd.pml import PML2D
from .receiver import SpectralGrid, power_metrics
from .reference.coupled import coupled_supermode_betas
from .waveguide_device import ContourMonitor, device_permittivity
from .waveguide_ports import (
    GuidedMonitor,
    GuidedPMLDrive,
    GuidedSource,
    discrete_guide_basis,
    guided_phase_gauge,
)

# Original curved design fixed by independent continuum splitting before FDTD.
# 5 lambda tapers and 3 lambda coupling section place 0.75 f0 near its
# first cross maximum; 1.375 f0 remains bar due to shorter evanescent tails.
WAVELENGTH_M = 1.55e-6
N_CORE = 1.7
WIDTH_WL = 0.25
LEAD_GAP_WL = 1.375
COUPLED_GAP_WL = 0.375
TAPER_WL = 5.0
COUPLED_LENGTH_WL = 3.0
FREQUENCY_RATIOS = (0.75, 0.875, 1.0, 1.125, 1.25, 1.375)
# The alternate straight-rail graded design keeps the same index/core
# width, avoids staircase bend radiation, and is tuned independently using
# the layered continuum equation. Hold design and acceptance fixed across
# meshes; the original curved design remains reproducible for comparison.
GRADED_RATIOS = tuple(k / 16 for k in range(11, 22))
GRADED_DESIGN = (0.75, 1.25)
DESIGN_INDICES = (1, 9)
POWER_FLOOR_W_M = 1e-6
PHASE_FLOOR_RATIO = 1e-4
# Existing lossless device power-balance tolerance, applied to measured
# useful incident bar-port power rather than nominal 1 W/m.
CONSERVATION_TOLERANCE = 0.02
F0 = C0 / WAVELENGTH_M


@dataclass(frozen=True)
class WDMGeometry:
    design: str
    frequency_ratios: tuple[float, ...]
    grid: Grid2D
    cells: np.ndarray
    lead: np.ndarray
    source_index: int
    left_plane: int
    right_plane: int
    device_start: int
    device_stop: int
    thickness_x: int
    thickness_y: int


def directional_geometry(cpw, *, extra_cladding_wl=0, design="graded"):
    """Fixed physical geometry on nested 16/32 wavelength grids.

    The graded variant uses straight rails and midpoint-sampled continuous
    centre-gap permittivity. The curved prototype uses midpoint-sampled
    rail-centre paths rounded to integer-cell shifts; rail widths and
    end/central gaps remain exact. The physical reference planes lie one
    reference wavelength before/after each finite device.
    """
    if isinstance(cpw, bool) or not isinstance(cpw, int) or cpw < 16 or cpw % 16:
        raise ValueError("cpw must be a positive multiple of 16")
    if (
        isinstance(extra_cladding_wl, bool)
        or not isinstance(extra_cladding_wl, int)
        or extra_cladding_wl < 0
    ):
        raise ValueError(
            "extra cladding must be a nonnegative integer wavelength count"
        )
    if design not in ("curved", "graded"):
        raise ValueError("unsupported WDM design")
    gap_wl = LEAD_GAP_WL if design == "curved" else 0.625
    ratios = FREQUENCY_RATIOS if design == "curved" else GRADED_RATIOS
    width = round(WIDTH_WL * cpw)
    outer = round(gap_wl * cpw / 2)
    inner = round(COUPLED_GAP_WL * cpw / 2)
    ny = 2 * (
        ((6 if design == "curved" else 7) + extra_cladding_wl) * cpw + outer + width
    )
    nx = round((22 if design == "curved" else 22.25) * cpw)
    delta = WAVELENGTH_M / cpw
    grid = Grid2D(nx, ny, delta, delta, 1 / (3 * cpw * F0))
    source, left = 3 * cpw, 4 * cpw
    start, stop = 5 * cpw, round((18 if design == "curved" else 18.25) * cpw)
    right = stop + cpw
    mid = ny // 2
    cells = np.ones((nx, ny), float)
    taper = round((TAPER_WL if design == "curved" else 2) * cpw)
    for i in range(nx):
        if design == "graded":
            gap = outer
            if start <= i < stop:
                u = min(1.0, (i - start + 0.5) / taper, (stop - i - 0.5) / taper)
                # Fixed straight rails, smooth longitudinal permittivity
                # grading only in the centre gap; no material dispersion.
                cells[i, mid - outer : mid + outer] = 1 + (1.05**2 - 1) * (
                    0.5 - 0.5 * math.cos(math.pi * u)
                )
        elif i < start or i >= stop:
            gap = outer
        elif i < start + taper:
            u = (i - start + 0.5) / taper
            gap = round(inner + (outer - inner) * (1 + math.cos(math.pi * u)) / 2)
        elif i >= stop - taper:
            u = (stop - i - 0.5) / taper
            gap = round(inner + (outer - inner) * (1 + math.cos(math.pi * u)) / 2)
        else:
            gap = inner
        cells[i, mid - gap - width : mid - gap] = N_CORE**2
        cells[i, mid + gap : mid + gap + width] = N_CORE**2
    cells.setflags(write=False)
    return WDMGeometry(
        design,
        ratios,
        grid,
        cells,
        cells[left],
        source,
        left,
        right,
        start,
        stop,
        2 * cpw,
        2 * cpw,
    )


def _graded_split(frequency_hz, gap_eps):
    """Independent TM_z transfer matrix through gap and core on a half-slab.

    Propagate (E, dE/d(y/lambda)) from the mirror plane, using cos/sin
    or cosh/sinh as appropriate. Match the derivative to the exterior
    exponentially decaying solution. No Yee matrices are used.
    """
    k0 = 2 * math.pi * frequency_hz / F0

    def advance(e, h, eps, n, length):
        ksq = k0**2 * (eps - n * n)
        if abs(ksq) < 1e-14:
            return e + h * length, h
        if ksq > 0:
            k = math.sqrt(ksq)
            sine, cosine = math.sin(k * length), math.cos(k * length)
            return cosine * e + sine * h / k, -k * sine * e + cosine * h
        k = math.sqrt(-ksq)
        sine, cosine = math.sinh(k * length), math.cosh(k * length)
        return cosine * e + sine * h / k, k * sine * e + cosine * h

    roots = []
    for odd in (False, True):

        def residual(n):
            e, h = advance(float(not odd), float(odd), gap_eps, n, 0.625 / 2)
            e, h = advance(e, h, N_CORE**2, n, WIDTH_WL)
            return h + k0 * math.sqrt(n * n - 1) * e

        # The largest root of each parity is the fundamental supermode.
        # Search from the upper boundary so a lower extra root is not
        # accidentally selected near the light line.
        upper = N_CORE
        fu = residual(upper)
        for i in range(1, 257):
            lower = N_CORE - (N_CORE - 1 - 1e-12) * i / 256
            fl = residual(lower)
            if fu * fl <= 0:
                for _ in range(54):
                    mid = (lower + upper) / 2
                    fm = residual(mid)
                    if fl * fm > 0:
                        lower, fl = mid, fm
                    else:
                        upper = mid
                roots.append((lower + upper) / 2)
                break
            upper, fu = lower, fl
        else:
            raise ValueError("independent continuum branch not found")
    if not roots[0] > roots[1]:
        raise ValueError("independent continuum splitting not resolved")
    return k0 * (roots[0] - roots[1]) / WAVELENGTH_M


def continuum_design(frequency_hz, *, samples=96, design="graded"):
    """Adiabatic local-supermode phase design guide (not an exact device solution)."""
    if not math.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("positive finite frequency required")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise ValueError("at least two integer quadrature samples required")
    if design == "graded":
        eps = [
            1 + (1.05**2 - 1) * (0.5 - 0.5 * math.cos(math.pi * (j + 0.5) / samples))
            for j in range(samples)
        ]
        phase = WAVELENGTH_M * (
            2 * _graded_split(frequency_hz, 1.0)
            + 9.25 * _graded_split(frequency_hz, 1.05**2)
            + 4 * sum(_graded_split(frequency_hz, v) for v in eps) / samples
        )
        return {
            "relative_phase_rad": phase,
            "drop_power_ideal": math.sin(phase / 2) ** 2,
        }
    if design != "curved":
        raise ValueError("unsupported WDM design")

    def split(gap_wl):
        even, odd = coupled_supermode_betas(
            1,
            N_CORE,
            WIDTH_WL * WAVELENGTH_M,
            gap_wl * WAVELENGTH_M,
            frequency_hz,
            "TM_z",
        )
        return even - odd

    gaps = [
        COUPLED_GAP_WL
        + (LEAD_GAP_WL - COUPLED_GAP_WL)
        * (1 + math.cos(math.pi * (j + 0.5) / samples))
        / 2
        for j in range(samples)
    ]
    phase = WAVELENGTH_M * (
        2 * split(LEAD_GAP_WL)
        + COUPLED_LENGTH_WL * split(COUPLED_GAP_WL)
        + 2 * TAPER_WL * sum(split(g) for g in gaps) / samples
    )
    return {"relative_phase_rad": phase, "drop_power_ideal": math.sin(phase / 2) ** 2}


def _lobe_reference(bases):
    """Shared M3 phase gauge plus physically positive lower-lobe reference."""
    if any(tuple(m.order for m in b.modes) != (0, 1) for b in bases):
        raise ValueError("WDM leads require exactly two bound Yee modes")
    gauges = np.stack([guided_phase_gauge(bases, i) for i in (0, 1)], axis=-1)
    anchors = np.empty(gauges.shape, complex)
    localization = np.empty((len(bases), 2))
    for j, b in enumerate(bases):
        mid = b.grid.ny // 2
        core = (b.epsilon_r > 1) & (np.arange(b.grid.ny) < mid)
        electric, magnetic = [], []
        for k, m in enumerate(b.modes):
            raw_e = m.electric
            # Ez samples reflect about a Yee vertex in TM_z.
            reflected = np.roll(raw_e[::-1], 1)
            if np.linalg.norm(raw_e - (-1) ** k * reflected) > 1e-6 * np.linalg.norm(
                raw_e
            ):
                raise ValueError("lead mode parity ambiguous")
            z = np.sum(raw_e[core] * gauges[j, k])
            if abs(z) <= 1e-12 * np.linalg.norm(raw_e):
                raise ValueError("missing physical lower-lobe phase reference")
            anchors[j, k] = np.conj(z) / abs(z)
            factor = anchors[j, k] * gauges[j, k]
            electric.append(factor * raw_e)
            magnetic.append(factor * m.magnetic)
        for k, sign in enumerate((1, -1)):
            e = (electric[0] + sign * electric[1]) / math.sqrt(2)
            h = (magnetic[0] + sign * magnetic[1]) / math.sqrt(2)
            flux = 0.5 * b.grid.dy * np.real(e * np.conj(h))
            # Split the central vertex evenly between leads.
            lower = float(np.sum(flux[:mid]) + 0.5 * flux[mid])
            upper = float(np.sum(flux[mid + 1 :]) + 0.5 * flux[mid])
            total = lower + upper
            if not np.isclose(total, 1, atol=1e-8):
                raise ValueError("localized lead total flux normalization failed")
            localization[j, k] = (lower if k == 0 else upper) / total
    if np.min(localization) < 0.98:
        raise ValueError("insufficient physical lead-port localization")
    return gauges, anchors, localization


def _localized(spectrum, gauges, anchors):
    aligned = spectrum / (gauges * anchors)
    return (aligned[..., [0]] + aligned[..., [1]] * np.array([1.0, -1.0])) / math.sqrt(
        2
    )


def _acquire(geometry, amplitudes, *, ramp_periods, settle_periods, window_periods):
    g = geometry
    grid = g.grid
    frequencies = np.asarray(g.frequency_ratios) * F0
    spectral = SpectralGrid(frequencies)
    cycles = round(1 / (F0 * grid.dt))
    steps = window_periods * cycles
    leakage = spectral.window_leakage(grid.dt, steps)
    if leakage > 1e-10:
        raise ValueError("CW window is not orthogonal")
    solver = Yee2D(
        grid, "TM_z", device_permittivity(grid, "TM_z", g.cells, x_pml_seam=True)
    )
    pml = PML2D(
        solver,
        thickness_x=g.thickness_x,
        thickness_y=g.thickness_y,
        allow_stratified_x=True,
    )
    bases = tuple(discrete_guide_basis(grid, "TM_z", g.lead, f) for f in frequencies)
    gauges, anchors, localization = _lobe_reference(bases)
    sources = []
    for order in (0, 1):
        beta = np.array([b.select(order).beta_rad_m for b in bases])
        # Lower-localized incident field at the physical left reference
        # plane, not arbitrary source plane, with arbitrary input phasors.
        phasors = (
            np.asarray(amplitudes)
            * anchors[:, order]
            * np.exp(-1j * beta * (g.left_plane - g.source_index) * grid.dx)
            / math.sqrt(2)
        )
        sources.append(
            GuidedSource(
                solver,
                g.lead,
                order=order,
                frequencies_hz=frequencies,
                amplitudes=phasors,
                start=g.source_index,
            )
        )
    drives = [GuidedPMLDrive(s, pml) for s in sources]
    aperture = max(d.max_discarded_fraction for d in drives)
    masks = {key: pml.active_mask(key) for key in ("Ez", "Hy")}
    state = pml.initial_state()
    windows = []
    contours = []
    modal_fluxes = []
    for n in range((settle_periods + 2 * window_periods) * cycles):
        if n >= settle_periods * cycles and (n - settle_periods * cycles) % steps == 0:
            monitors = (
                GuidedMonitor(solver, bases[0], g.left_plane),
                GuidedMonitor(solver, bases[0], g.right_plane),
            )
            flux_monitors = [
                ContourMonitor(
                    grid,
                    "TM_z",
                    g.left_plane,
                    g.right_plane,
                    g.thickness_y + 1,
                    grid.ny - g.thickness_y - 1,
                    b.frequency_hz,
                )
                for b in bases
            ]
        ramp = 0.5 * (1 - math.cos(math.pi * min(1.0, n / (ramp_periods * cycles))))
        h0, e0 = sources[0].corrections(state)
        h1, e1 = sources[1].corrections(state)
        dh = {k: ramp * (h0[k] + h1[k]) for k in h0}
        de = {k: ramp * (e0[k] + e1[k]) for k in e0}
        for k, a in (*dh.items(), *de.items()):
            a[masks[k]] = 0.0
        nxt = pml.step(state, magnetic_correction=dh, electric_correction=de)
        if n >= settle_periods * cycles:
            for monitor in monitors:
                monitor.record(state, nxt)
            for mon in flux_monitors:
                mon.record(state, nxt)
            if (n + 1 - settle_periods * cycles) % steps == 0:
                output = []
                raw_modes = []
                for monitor in monitors:
                    raw = [monitor.spectrum(b) for b in bases]
                    raw_modes.append(
                        [
                            float(
                                sum(
                                    math.cos(m.beta_rad_m * grid.dx / 2)
                                    * math.cos(math.pi * b.frequency_hz * grid.dt)
                                    * (r.forward_power_w_m[k] - r.backward_power_w_m[k])
                                    for k, m in enumerate(b.modes)
                                )
                            )
                            for b, r in zip(bases, raw)
                        ]
                    )
                    for direction in ("forward", "backward"):
                        s = np.stack([getattr(r, direction) for r in raw])
                        output.append(_localized(s, gauges, anchors))
                windows.append(np.asarray(output))
                spectra = [m.spectrum() for m in flux_monitors]
                contours.append(
                    [
                        [f.left_plus_x, f.right_plus_x, f.bottom_plus_y, f.top_plus_y]
                        for f in spectra
                    ]
                )
                modal_fluxes.append(raw_modes)
        state = nxt
    return (
        np.asarray(windows),
        np.asarray(contours),
        np.asarray(modal_fluxes),
        localization,
        float(aperture),
        float(leakage),
    )


def _calibrate(windows):
    # Four directional rows: input forward, input backward, output forward,
    # output backward; each has bar and drop modal amplitudes.
    incident = windows[-1, 0, :, 0]
    if np.any(abs(incident) ** 2 < POWER_FLOOR_W_M):
        raise ValueError("sweep incident line below declared floor")
    return windows[-1] / incident[None, :, None]


def _channel_report(s, frequencies, design_indices):
    rows = []
    for i, f in enumerate(frequencies):
        powers = abs(s[:, i]) ** 2
        rows.append(
            {
                "frequency_hz": float(f),
                "wavelength_m": float(C0 / f),
                "reflected_power": powers[1].tolist(),
                "transmitted_power": powers[2].tolist(),
                "unwanted_incident_power": float(powers[0, 1]),
                "incoming_right_power": powers[3].tolist(),
                "bar": power_metrics(
                    1.0,
                    float(powers[2, 0]),
                    float(powers[2, 1]),
                    floor_w_m=POWER_FLOOR_W_M,
                ),
                "drop": power_metrics(
                    1.0,
                    float(powers[2, 1]),
                    float(powers[2, 0]),
                    floor_w_m=POWER_FLOOR_W_M,
                ),
                "design_channel": "drop"
                if i == design_indices[0]
                else "bar"
                if i == design_indices[1]
                else None,
            }
        )
    for row in rows:
        for name in ("bar", "drop"):
            xt = row[name]["crosstalk_db"]
            # Positive desired-to-unwanted isolation, inverse crosstalk.
            # A below-floor line remains unqualified instead of clipping dB.
            row[name]["isolation_db"] = None if xt is None else -xt
    return rows


def _qualifies(row, desired):
    other = 1 - desired
    return (
        row["transmitted_power"][desired] >= 0.8
        and row["transmitted_power"][other] <= 0.1
        and max(row["reflected_power"]) <= 0.1
        and row["unwanted_incident_power"] <= 0.01
        and max(row["incoming_right_power"]) <= 0.01
    )


def _sampled_passband(rows, center, desired):
    # No interpolation or out-of-scan bandwidth extrapolation. Return
    # passing sample centers and neighbouring failed sample brackets.
    if not _qualifies(rows[center], desired):
        return {
            "passing_sample_span_hz": None,
            "lower_failed_sample_hz": None,
            "upper_failed_sample_hz": None,
        }
    low = high = center
    while low > 0 and _qualifies(rows[low - 1], desired):
        low -= 1
    while high < len(rows) - 1 and _qualifies(rows[high + 1], desired):
        high += 1
    return {
        "passing_sample_span_hz": [
            rows[low]["frequency_hz"],
            rows[high]["frequency_hz"],
        ],
        "lower_failed_sample_hz": None if low == 0 else rows[low - 1]["frequency_hz"],
        "upper_failed_sample_hz": None
        if high == len(rows) - 1
        else rows[high + 1]["frequency_hz"],
    }


def _linearity(dual, singles, design_indices):
    expected = sum(singles.values())
    err = abs(dual - expected)
    denom = abs(expected[-1, 0, :, 0]) ** 2
    # Only active design frequencies have a calibrated nonzero incident line.
    active = list(design_indices)
    # Advanced numpy indexing places the frequency dimension first.
    # Use explicit take to keep every row/port paired with the correct input.
    target = np.take(expected[-1], active, axis=1)
    actual = np.take(dual[-1], active, axis=1)
    launch = denom[active]
    predicted_power = abs(target) ** 2 / launch[None, :, None]
    measured_power = abs(actual) ** 2 / launch[None, :, None]
    power_difference = abs(measured_power - predicted_power)
    usable = predicted_power >= PHASE_FLOOR_RATIO
    relative_error = float(np.max(power_difference[usable] / predicted_power[usable]))
    phase_error = float(
        np.max(abs(np.angle(actual[usable] * np.conj(target[usable]), deg=True)))
    )
    inactive = [i for i in range(dual.shape[2]) if i not in design_indices]
    leakage = max(
        float(np.max(abs(v[-1, :, j]) ** 2 / abs(v[-1, 0, i, 0]) ** 2))
        for i, v in singles.items()
        for j in range(v.shape[2])
        if j != i
    )
    dual_leak = (
        float(np.max(abs(np.take(dual[-1], inactive, axis=1)) ** 2) / np.min(launch))
        if inactive
        else 0.0
    )
    return {
        "max_absolute_power_difference_launched": float(np.max(power_difference)),
        "max_relative_power_difference_above_floor": relative_error,
        "max_phase_error_deg_above_floor": phase_error,
        "qualified_coefficients": int(np.sum(usable)),
        "phase_floor_normalized_power": PHASE_FLOOR_RATIO,
        "max_single_inactive_power_ratio": leakage,
        "max_dual_inactive_power_ratio": dual_leak,
        "max_raw_complex_superposition_error": float(np.max(err)),
        "passed": bool(
            np.max(power_difference) <= 0.02
            and relative_error <= 0.02
            and phase_error <= 3
            and leakage <= 1e-6
            and dual_leak <= 1e-6
        ),
    }


def _flux_accounting(windows, contours, raw_modes, active_indices):
    """Lossless closed-contour check for each launched line and both windows.

    The independently sampled signed outward Poynting flux must vanish in
    steady state. Normalize it by measured forward bar-port line power (W/m),
    not by nominal source power or net contour ingress; never infer absorption
    from the residual. Inactive tones have no usable incident denominator.
    """

    def finite_or_none(value):
        return float(value) if np.isfinite(value) else None

    reports = []
    for j in active_indices:
        per_window = []
        for k in range(len(windows)):
            left, right, bottom, top = contours[k, j]
            in_modes, out_modes = raw_modes[k, :, j]
            p = abs(windows[k, 0, j, 0]) ** 2
            with np.errstate(over="ignore", invalid="ignore"):
                lateral = top - bottom
                unassigned = (right - out_modes) - (left - in_modes)
                balance = right - left + lateral
            usable = np.isfinite(p) and p >= POWER_FLOOR_W_M
            relative = finite_or_none(abs(balance) / p) if usable else None
            per_window.append(
                {
                    "incident_power_w_m": finite_or_none(p),
                    "lateral_raw_w_m": finite_or_none(lateral),
                    "unassigned_x_raw_w_m": finite_or_none(unassigned),
                    "raw_balance_signed_w_m": finite_or_none(balance),
                    "raw_balance_error_w_m": finite_or_none(abs(balance)),
                    "raw_balance_relative_to_incident": relative,
                    "passed": bool(
                        np.isfinite(contours[k, j]).all()
                        and relative is not None
                        and relative <= CONSERVATION_TOLERANCE
                    ),
                }
            )
        reports.append(
            {
                # Preserve the final-window diagnostic keys used by existing users.
                **per_window[-1],
                "frequency_index": int(j),
                "windows": per_window,
                "passed": all(row["passed"] for row in per_window),
            }
        )
    return reports


def run_wdm(
    cpw=16,
    *,
    ramp_periods=12,
    settle_periods=48,
    window_periods=16,
    extra_cladding_wl=0,
    singles=True,
    design="graded",
):
    """Simulate a sweep, an actual simultaneous design pair, and each single.

    Complex coefficients are referenced to a unit incident bar-port line
    at the fixed left plane, without phase deembedding. Output line powers
    are calibrated from measured input, not from the ideal design formula.
    This is one S column, not a full four-port scattering matrix.
    The independent lossless contour balance is gated for both measured
    windows at all active lines. With singles=False, only the sweep is
    performed and no complete (dual/single) qualification is claimed.
    """
    if any(
        isinstance(v, bool) or not isinstance(v, int) or v <= 0
        for v in (ramp_periods, settle_periods, window_periods)
    ):
        raise ValueError("period counts must be positive integers")
    if settle_periods < ramp_periods or window_periods % (
        16 if design == "graded" else 8
    ):
        raise ValueError("settle before measuring; orthogonal window periods required")
    g = directional_geometry(cpw, extra_cladding_wl=extra_cladding_wl, design=design)
    f = np.asarray(g.frequency_ratios) * F0
    design_indices = (
        tuple(g.frequency_ratios.index(x) for x in GRADED_DESIGN)
        if design == "graded"
        else (0, len(f) - 1)
    )
    phasors = np.exp(1j * np.arange(len(f)) * 0.43)

    def acquire(a):
        return _acquire(
            g,
            a,
            ramp_periods=ramp_periods,
            settle_periods=settle_periods,
            window_periods=window_periods,
        )

    windows, contours, raw_modes, loc, aperture, leakage = acquire(phasors)
    s = _calibrate(windows)
    rows = _channel_report(s, f, design_indices)
    fluxes = _flux_accounting(windows, contours, raw_modes, range(len(rows)))
    prior_s = windows[0] / windows[0, 0, :, 0][None, :, None]
    steady_error = float(np.max(abs(s - prior_s)))
    actual_incident_power = abs(windows[-1, 0, :, 0]) ** 2
    incident_error = float(np.max(abs(actual_incident_power - 1)))
    result = {
        "design": design,
        "grid": {
            "nx": g.grid.nx,
            "ny": g.grid.ny,
            "dx_m": g.grid.dx,
            "dy_m": g.grid.dy,
            "dt_s": g.grid.dt,
        },
        "geometry": {
            "wavelength_m": WAVELENGTH_M,
            "core_index": N_CORE,
            "rail_width_m": WIDTH_WL * WAVELENGTH_M,
            "lead_gap_m": (LEAD_GAP_WL if design == "curved" else 0.625) * WAVELENGTH_M,
            "device_start_x_m": g.device_start * g.grid.dx,
            "device_end_x_m": g.device_stop * g.grid.dx,
            "source_x_m": g.source_index * g.grid.dx,
            "taper_length_m": (TAPER_WL if design == "curved" else 2) * WAVELENGTH_M,
            "central_length_m": (COUPLED_LENGTH_WL if design == "curved" else 9.25)
            * WAVELENGTH_M,
            "central_gap_index": None if design == "curved" else 1.05,
            "central_gap_m": COUPLED_GAP_WL * WAVELENGTH_M
            if design == "curved"
            else 0.625 * WAVELENGTH_M,
            "pml_x_cells": g.thickness_x,
            "pml_y_cells": g.thickness_y,
        },
        "polarization": "TM_z",
        "ramp_periods": ramp_periods,
        "settle_periods": settle_periods,
        "window_periods": window_periods,
        "incident_power_w_m": actual_incident_power,
        "max_incident_relative_power_error": incident_error,
        "frequencies_hz": f,
        "wavelengths_m": C0 / f,
        "cpw": cpw,
        "reference_planes_m": (g.left_plane * g.grid.dx, g.right_plane * g.grid.dx),
        "window_start_s": settle_periods / F0,
        "window_duration_s": window_periods / F0,
        "window_leakage_bound": leakage,
        "incident_floor_w_m": POWER_FLOOR_W_M,
        "ratio_floor_relative_to_one_w_m_reference": POWER_FLOOR_W_M,
        "calibrated_direction_rows": (
            "incident_forward",
            "reflected",
            "transmitted",
            "output_backward",
        ),
        "localized_port_order": ("bar_lower", "drop_upper"),
        "port_localization": loc,
        "aperture_discarded_fraction": aperture,
        "source_phasors": phasors,
        "raw_simultaneous_windows": windows,
        "raw_contour_windows": contours,
        "raw_mode_flux_windows": raw_modes,
        # True scattering column: one incident lower port, four outgoing
        # physical modal port coordinates. Keep input and backwards-output
        # diagnostics separately rather than calling them S entries.
        "s_column": np.concatenate([s[1], s[2]], axis=1),
        "scattering_ports": ("left_bar", "left_drop", "right_bar", "right_drop"),
        "calibrated_directions": s,
        "rows": rows,
        "flux_accounting": fluxes,
        "conservation_tolerance_relative_to_incident": CONSERVATION_TOLERANCE,
        "conservation_passed": all(row["passed"] for row in fluxes),
        "max_steady_complex_error": steady_error,
        "design_indices": design_indices,
        "sampled_passbands": {
            "drop": _sampled_passband(rows, design_indices[0], 1),
            "bar": _sampled_passband(rows, design_indices[1], 0),
        },
        "routing_passed": all(
            _qualifies(rows[i], d) for i, d in zip(design_indices, (1, 0))
        )
        and incident_error <= 0.01,
        "steady_passed": steady_error <= 0.01,
        "linearity": None,
        "passed": False,
    }
    if singles:
        pair = np.zeros_like(phasors)
        pair[list(design_indices)] = phasors[list(design_indices)]
        dual, dual_contours, dual_modes, *_ = acquire(pair)
        solo = {}
        solo_contours = {}
        solo_modes = {}
        for i in design_indices:
            a = np.zeros_like(phasors)
            a[i] = phasors[i]
            solo[i], solo_contours[i], solo_modes[i], *_ = acquire(a)
        result["raw_single_windows"] = solo
        result["raw_dual_windows"] = dual
        result["raw_dual_contour_windows"] = dual_contours
        result["raw_dual_mode_flux_windows"] = dual_modes
        result["raw_single_contour_windows"] = solo_contours
        result["raw_single_mode_flux_windows"] = solo_modes
        result["dual_flux_accounting"] = _flux_accounting(
            dual, dual_contours, dual_modes, design_indices
        )
        result["single_flux_accounting"] = [
            _flux_accounting(solo[i], solo_contours[i], solo_modes[i], (i,))[0]
            for i in design_indices
        ]
        result["conservation_passed"] = bool(
            result["conservation_passed"]
            and all(row["passed"] for row in result["dual_flux_accounting"])
            and all(row["passed"] for row in result["single_flux_accounting"])
        )
        result["linearity"] = _linearity(dual, solo, design_indices)
        pair_reports = []
        single_reports = []
        steady_errors = []
        incident_errors = []
        for i, d in zip(design_indices, (1, 0)):
            for samples, reports in ((dual, pair_reports), (solo[i], single_reports)):
                active = samples[:, :, i : i + 1, :]
                coef = _calibrate(active)
                row = _channel_report(coef, f[i : i + 1], (0, 0))[0]
                row["design_channel"] = "drop" if d == 1 else "bar"
                reports.append(row)
                first = active[0] / active[0, 0, :, 0][None, :, None]
                steady_errors.append(float(np.max(abs(first - coef))))
                incident_errors.append(float(abs(abs(active[-1, 0, 0, 0]) ** 2 - 1)))
        result["dual_design_rows"] = pair_reports
        result["single_design_rows"] = single_reports
        result["max_dual_single_steady_complex_error"] = max(steady_errors)
        result["max_dual_single_incident_power_error"] = max(incident_errors)
        result["routing_passed"] = bool(
            result["routing_passed"]
            and all(
                _qualifies(row, d)
                for rows_run in (pair_reports, single_reports)
                for row, d in zip(rows_run, (1, 0))
            )
            and max(incident_errors) <= 0.01
        )
        result["steady_passed"] = bool(
            result["steady_passed"] and max(steady_errors) <= 0.01
        )
        result["passed"] = bool(
            result["routing_passed"]
            and result["steady_passed"]
            and result["linearity"]["passed"]
            and result["conservation_passed"]
        )
    return result
