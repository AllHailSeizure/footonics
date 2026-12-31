"""Spatial-mode multiplexing in a real, lossless 2D scalar-polarized slab.

Mode IDs belong to a single physical port. Coherent complex coefficients in
sqrt(W/m) are measured with the canonical receiver gauge, not inferred from
visual intensity or inferred modal powers. The ideal straight-band experiment
uses exact two-plane initialized tones (not a zero-start packet). Separate
zero-start scattering experiments validate asymmetric conversion and flux.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .fdtd import C0, EPSILON0, MU0, Grid2D, Yee2D
from .fdtd.pml import PML2D
from .receiver import (
    Channel,
    SpectralGrid,
    compare_waveforms,
    power_metrics,
    receive_modal_band,
)
from .reference.slab import slab_modes
from .waveguide_device import ContourMonitor, device_permittivity, device_s_matrix
from .waveguide_ports import (
    GuidedMonitor,
    GuidedPMLDrive,
    GuidedSource,
    discrete_guide_basis,
    guide_permittivity,
    guided_phase_gauge,
)


@dataclass(frozen=True)
class MdmConfig:
    wavelength_m: float = 1.55e-6
    cells_per_wavelength: int = 16
    polarization: str = "TM_z"
    extra_cladding_wavelengths: int = 0

    def __post_init__(self):
        if (
            isinstance(self.wavelength_m, (bool, np.bool_))
            or not isinstance(self.wavelength_m, Real)
            or not math.isfinite(self.wavelength_m)
            or self.wavelength_m <= 0
        ):
            raise ValueError("finite positive vacuum wavelength required")
        if (
            type(self.cells_per_wavelength) is not int
            or self.cells_per_wavelength < 16
            or self.cells_per_wavelength % 8
        ):
            raise ValueError(
                "integer mesh of at least 16 cells/wavelength, multiple of 8"
            )
        if self.polarization not in ("TM_z", "TE_z"):
            raise ValueError("one scalar polarization must be selected")
        if (
            type(self.extra_cladding_wavelengths) is not int
            or self.extra_cladding_wavelengths < 0
        ):
            raise ValueError("nonnegative integer extra cladding required")

    @property
    def frequency_hz(self):
        return C0 / self.wavelength_m

    @property
    def width_m(self):
        return 0.75 * self.wavelength_m

    def _grid_profile(self, x_wavelengths, cladding_wavelengths):
        n = self.cells_per_wavelength
        cl = (cladding_wavelengths + self.extra_cladding_wavelengths) * n
        profile = np.r_[np.ones(cl), np.full(3 * n // 4, 2.25), np.ones(cl)]
        d = self.wavelength_m / n
        g = Grid2D(
            x_wavelengths * n, len(profile), d, d, 1 / (self.frequency_hz * 3 * n)
        )
        return g, profile

    def straight_geometry(self):
        return self._grid_profile(8, 3)

    def device_geometry(self):
        """Same-width guide, displaced +1/8 lambda for x=5...7 lambda.

        Interfaces and offset are exactly aligned for all admitted meshes.
        All physical ports and source planes lie in the original guide.
        """
        n = self.cells_per_wavelength
        g, er = self._grid_profile(12, 8)
        cells = np.broadcast_to(er, (g.nx, g.ny)).copy()
        cells[5 * n : 7 * n] = np.roll(er, n // 8)
        params = {
            "left_plane": 4 * n,
            "right_plane": 8 * n,
            "source_index": 3 * n,
            "thickness_x": 2 * n,
            "thickness_y": 2 * n,
            "frequency_hz": self.frequency_hz,
            "sigma_hz": 0.023 * self.frequency_hz,
            "delay_s": 32 / self.frequency_hz,
            "steps": 80 * 3 * n,
        }
        return g, er, cells, params


# Reuse the existing straight-guide complex and energy error limits on
# each calibrated tone; qualify every scheduled line, never a selected band.
_STRAIGHT_LINE_POWER_FLOOR_W_M = 1e-8
_STRAIGHT_COMPLEX_RELATIVE_LIMIT = 0.02
_STRAIGHT_POWER_RELATIVE_LIMIT = 0.02


@dataclass(frozen=True)
class StraightSpectralFidelity:
    """Worst errors over all scheduled tones, modes and receiving planes."""

    min_input_line_power_w_m: float
    max_launch_complex_relative_error: float
    max_launch_power_relative_error: float
    max_propagation_complex_relative_error: float
    max_propagation_power_relative_error: float

    @property
    def passed(self):
        complex_errors = (
            self.max_launch_complex_relative_error,
            self.max_propagation_complex_relative_error,
        )
        power_errors = (
            self.max_launch_power_relative_error,
            self.max_propagation_power_relative_error,
        )
        return bool(
            math.isfinite(self.min_input_line_power_w_m)
            and self.min_input_line_power_w_m >= _STRAIGHT_LINE_POWER_FLOOR_W_M
            and all(
                0 <= e <= _STRAIGHT_COMPLEX_RELATIVE_LIMIT for e in complex_errors
            )
            and all(0 <= e <= _STRAIGHT_POWER_RELATIVE_LIMIT for e in power_errors)
        )


def _straight_spectral_fidelity(scheduled_input, betas, planes_m, measured):
    """Validate a calibrated desired-mode observation against straight Yee propagation.

    The launch control compares the actual input coefficients to the scheduled
    input-plane coefficients. Propagation uses the actual measured input and
    the exact discrete beta of each tone, not nominal total power or a fitted
    gain. No tone may be dropped (including a vanishing measured output).
    """
    scheduled_input = np.asarray(scheduled_input, complex)
    betas = np.asarray(betas, float)
    planes_m = np.asarray(planes_m, float)
    measured = np.asarray(measured, complex)
    if (
        scheduled_input.ndim != 2
        or not all(scheduled_input.shape)
        or betas.shape != scheduled_input.shape
        or planes_m.ndim != 1
        or len(planes_m) < 2
        or measured.shape != (len(planes_m), *scheduled_input.shape)
        or not all(
            np.isfinite(v).all()
            for v in (scheduled_input, betas, planes_m, measured)
        )
        or np.any(np.diff(planes_m) <= 0)
    ):
        raise ValueError("inconsistent or nonfinite straight spectral measurements")
    input_power = abs(measured[0]) ** 2
    scheduled_power = abs(scheduled_input) ** 2
    if (
        not np.isfinite(input_power).all()
        or not np.isfinite(scheduled_power).all()
        or np.any(input_power < _STRAIGHT_LINE_POWER_FLOOR_W_M)
        or np.any(scheduled_power < _STRAIGHT_LINE_POWER_FLOOR_W_M)
    ):
        raise ValueError("every straight input tone must exceed the measured floor")
    expected = measured[0][None, :, :] * np.exp(
        1j * (planes_m[:, None, None] - planes_m[0]) * betas[None, :, :]
    )
    error = (
        float(np.max(abs(measured[0] - scheduled_input) / abs(scheduled_input))),
        float(np.max(abs(input_power / scheduled_power - 1))),
        float(np.max(abs(measured - expected) / abs(measured[0])[None, :, :])),
        float(np.max(abs(abs(measured) ** 2 / input_power[None, :, :] - 1))),
    )
    if not all(math.isfinite(e) for e in error):
        raise ValueError("nonfinite straight spectral fidelity")
    return StraightSpectralFidelity(float(np.min(input_power)), *error)


@dataclass(frozen=True)
class StraightMdm:
    frequencies_hz: np.ndarray
    source_coefficients: np.ndarray
    planes_m: np.ndarray
    measured_simultaneous: np.ndarray
    measured_independent: np.ndarray
    backward_simultaneous: np.ndarray
    backward_independent: np.ndarray
    electric_probe: np.ndarray
    electric_probe_reference: np.ndarray
    group_delay_s: np.ndarray
    continuum_delay_s: np.ndarray
    beat_length_m: float
    continuum_beat_length_m: float
    straight_unwanted_fraction: float
    desired_energy_error: float
    superposition_error: float
    beat_probe_error: float
    backward_fraction: float
    independent_spectral_fidelity: StraightSpectralFidelity
    simultaneous_spectral_fidelity: StraightSpectralFidelity
    phase_fit_usable_count: np.ndarray
    phase_distortion: np.ndarray
    phase_launch_usable_power_fraction: np.ndarray
    phase_received_usable_power_fraction: np.ndarray

    @property
    def differential_delay_s(self):
        return float(self.group_delay_s[1] - self.group_delay_s[0])

    @property
    def continuum_differential_delay_s(self):
        return float(self.continuum_delay_s[1] - self.continuum_delay_s[0])

    @property
    def passed(self):
        return bool(
            self.straight_unwanted_fraction <= 0.01
            and self.desired_energy_error <= 0.02
            and self.superposition_error <= 0.02
            and self.backward_fraction <= 0.01
            and self.beat_probe_error <= 0.02
            and abs(self.beat_length_m / self.continuum_beat_length_m - 1) <= 0.05
            and np.max(abs(self.group_delay_s / self.continuum_delay_s - 1)) <= 0.05
            and self.independent_spectral_fidelity.passed
            and self.simultaneous_spectral_fidelity.passed
            and np.all(self.phase_fit_usable_count == len(self.frequencies_hz))
        )


def straight_mdm(config: MdmConfig) -> StraightMdm:
    """Measure two coherent distinct spectra with physical Yee updates.

    Nine commensurate tones at f0 + k*f0/64, k=-4..4. Independently varying
    weights/phases for the two modes; relative launch delay and phase are
    nonzero. Rectangular time window is a full 64-cycle spectral recurrence.
    Each tone is a real Yee field and all updates are performed. The two
    single-mode controls use the same physical input and output planes.
    """
    g, er = config.straight_geometry()
    n = config.cells_per_wavelength
    f0 = config.frequency_hz
    freqs = f0 * (1 + np.arange(-4, 5) / 64)
    spectral_grid = SpectralGrid(freqs)
    k = np.arange(-4, 5)
    a = np.stack(
        [
            np.exp(-0.5 * (k / 1.5) ** 2),
            0.75j * np.exp(-0.5 * ((k - 0.5) / 1.7) ** 2) * np.exp(2j * np.pi * k / 8),
        ]
    )
    pol = config.polarization
    sol = Yee2D(g, pol, guide_permittivity(g, pol, er))
    bases = tuple(discrete_guide_basis(g, pol, er, f) for f in freqs)
    if any(tuple(m.order for m in b.modes) != (0, 1) for b in bases):
        raise ValueError(
            "require exactly two well-confined modal orders over entire band"
        )
    betas = np.array([[b.select(j).beta_rad_m for b in bases] for j in (0, 1)])
    refs = np.array(
        [
            [m.beta_rad_m for m in slab_modes(1.0, 1.5, 1.0, config.width_m, f, pol)]
            for f in freqs
        ]
    ).T
    if refs.shape != betas.shape:
        raise ValueError("continuum mode count differs; exclude near cutoff")

    # Measure several spatial planes for the beating of two mode fields.
    xp = np.array([n, 2 * n, 3 * n, 4 * n, 5 * n, 6 * n])
    gauge = np.array([guided_phase_gauge(bases, j) for j in (0, 1)])
    e_name = "Ez" if pol == "TM_z" else "Ey"
    # Choose a fixed off-axis probe in the core, not a symmetry node.
    y_index = len(er) // 2 + n // 8
    steps = 64 * 3 * n
    center = len(freqs) // 2

    def run(selected):
        sources = [
            GuidedSource(
                sol,
                er,
                order=j,
                frequencies_hz=freqs,
                amplitudes=a[j],
                start=2,
                stop=g.nx - 2,
            )
            for j in selected
        ]
        fields = [s.initial_state().fields for s in sources]
        state = sol.initial_state(
            **{key: sum(f[key] for f in fields) for key in sol.components}
        )
        monitors = [GuidedMonitor(sol, bases[center], int(x)) for x in xp]
        probe = np.zeros(len(xp), complex)
        for t in range(steps):
            probe += (
                np.exp(2j * np.pi * f0 * t * g.dt) * state.fields[e_name][xp, y_index]
            )
            corrections = [s.corrections(state) for s in sources]
            h0, e0 = corrections[0]
            h = {key: sum(hh[key] for hh, _ in corrections) for key in h0}
            e = {key: sum(ee[key] for _, ee in corrections) for key in e0}
            nxt = sol.step(state, magnetic_correction=h, electric_correction=e)
            for monitor in monitors:
                monitor.record(state, nxt)
            state = nxt
        forward = np.empty((len(xp), 2, len(freqs)), complex)
        backward = forward.copy()
        for i, monitor in enumerate(monitors):
            # Project each actual window once. Sharing the same spectrum
            # is essential when comparing separate receiver mode IDs.
            spectra = [monitor.spectrum(b) for b in bases]
            times = monitor.times_s
            for j in (0, 1):
                for direction, output in (("forward", forward), ("backward", backward)):
                    rx = receive_modal_band(
                        Channel(
                            f"mdm{j}",
                            f"x{i}",
                            pol,
                            j,
                            monitor.x_index * g.dx,
                            direction,
                        ),
                        bases,
                        spectra,
                        window_start_s=float(times[0]),
                        window_steps=len(times),
                    )
                    output[i, j] = rx.amplitudes_sqrt_w_m
        return forward, backward, 2 * probe / steps

    sim, back, probe = run((0, 1))
    singles = [run((j,)) for j in (0, 1)]
    independent = np.stack([v[0] for v in singles])
    independent_back = np.stack([v[1] for v in singles])
    expected = a[None, :, :] * np.exp(
        1j * (xp[:, None, None] - 2) * g.dx * betas[None, :, :]
    )
    # Electric beating at one off-axis probe, compare actual physical DFT
    # against independent modal profile + phase reconstruction.
    profile = np.array(
        [bases[center].select(j).electric[y_index] * gauge[j, center] for j in (0, 1)]
    )
    ref_probe = expected[:, :, center] @ profile
    return _reduce_straight_measurements(
        spectral_grid,
        a,
        xp * g.dx,
        expected[0],
        betas,
        refs,
        sim,
        independent,
        back,
        independent_back,
        probe,
        ref_probe,
    )


def _reduce_straight_measurements(
    spectral_grid,
    a,
    planes_m,
    scheduled_input,
    betas,
    refs,
    sim,
    independent,
    back,
    independent_back,
    probe,
    ref_probe,
):
    """Reduce measured spectra and probe data; keep each qualification explicit."""
    freqs = spectral_grid.frequencies_hz
    f0 = spectral_grid.carrier_hz
    center = len(freqs) // 2
    # Explicit independent launch crosstalk (unwanted/desired), never
    # subtract the two intentionally present channels from one another.
    unwanted = max(
        np.max(
            np.sum(abs(independent[j, :, 1 - j]) ** 2, axis=-1)
            / np.sum(abs(independent[j, :, j]) ** 2, axis=-1)
        )
        for j in (0, 1)
    )
    # Only each independently launched control's own mode is compared
    # here; unwanted cross modes retain their separate leakage metric.
    desired_independent = np.stack([independent[j, :, j] for j in (0, 1)], axis=1)
    independent_fidelity = _straight_spectral_fidelity(
        scheduled_input, betas, planes_m, desired_independent
    )
    simultaneous_fidelity = _straight_spectral_fidelity(
        scheduled_input, betas, planes_m, sim
    )
    energy_error = np.max(
        abs(np.sum(abs(sim) ** 2, axis=-1) / np.sum(abs(a) ** 2, axis=-1) - 1)
    )
    superposition = np.max(
        np.linalg.norm(sim - independent.sum(axis=0), axis=-1)
        / np.linalg.norm(sim, axis=-1)
    )
    back_ratio = np.max(
        np.sum(abs(back) ** 2, axis=-1) / np.sum(abs(sim) ** 2, axis=-1)
    )
    # Differential delay measured from the actual output/input phase slopes.
    phase_fits = [
        compare_waveforms(
            spectral_grid,
            sim[0, j],
            sim[-1, j],
            floor_w_m=_STRAIGHT_LINE_POWER_FLOOR_W_M,
        )
        for j in (0, 1)
    ]
    delays = np.array([p["delay_s"] for p in phase_fits])
    # Independent semi-infinite slab roots on the same measured band, not
    # the numerical eigenvalues used in source or overlap.
    xdist = planes_m[-1] - planes_m[0]
    ref_delay = np.array(
        [np.polyfit(freqs - f0, xdist * refs[j], 1)[0] / (2 * np.pi) for j in (0, 1)]
    )
    phases = np.unwrap(np.angle(sim[:, 0, center] / sim[:, 1, center]))
    beta_delta = np.polyfit(planes_m, phases, 1)[0]
    beat = 2 * np.pi / abs(beta_delta)
    ref_beat = 2 * np.pi / abs(refs[0, center] - refs[1, center])
    probe_error = np.linalg.norm(probe - ref_probe) / np.linalg.norm(ref_probe)
    return StraightMdm(
        freqs,
        a,
        planes_m,
        sim,
        independent,
        back,
        independent_back,
        probe,
        ref_probe,
        delays,
        ref_delay,
        beat,
        ref_beat,
        float(unwanted),
        float(energy_error),
        float(superposition),
        float(probe_error),
        float(back_ratio),
        independent_fidelity,
        simultaneous_fidelity,
        np.array([len(p["usable_bins"]) for p in phase_fits]),
        np.array([p["normalized_distortion"] for p in phase_fits]),
        np.array([p["launch_usable_power_fraction"] for p in phase_fits]),
        np.array([p["received_usable_power_fraction"] for p in phase_fits]),
    )


@dataclass(frozen=True)
class MixedDevice:
    s: np.ndarray
    modal_orders: tuple
    reciprocity_error: float
    cross_power: float
    max_raw_balance_error: float
    max_corrected_balance_error: float
    lateral_raw_fraction: np.ndarray
    signed_x_residual_fraction: np.ndarray
    max_spurious_incoming_fraction: float
    max_field_residual: float
    max_aperture_discarded: float
    simultaneous_incident: np.ndarray
    simultaneous_outgoing: np.ndarray
    simultaneous_prediction: np.ndarray
    simultaneous_complex_error: float
    simultaneous_raw_balance_error: float
    simultaneous_corrected_balance_error: float
    simultaneous_lateral_raw_fraction: float
    simultaneous_signed_x_residual_fraction: float
    simultaneous_field_residual: float

    @property
    def passed(self):
        return bool(
            self.reciprocity_error <= 0.02
            and self.cross_power >= 1e-3
            and self.max_raw_balance_error <= 0.02
            and self.max_corrected_balance_error <= 0.02
            and self.max_spurious_incoming_fraction <= 0.01
            and self.max_field_residual < 0.005
            and self.max_aperture_discarded <= 1e-6
            and self.simultaneous_complex_error <= 0.02
            and self.simultaneous_raw_balance_error <= 0.02
            and self.simultaneous_corrected_balance_error <= 0.02
            and self.simultaneous_field_residual < 0.005
        )


def _mixed_launch(grid, pol, er, cells, params, basis, gauge):
    """One actual two-source zero-start experiment in shifted slab geometry."""
    sol = Yee2D(grid, pol, device_permittivity(grid, pol, cells, x_pml_seam=True))
    pml = PML2D(
        sol,
        thickness_x=params["thickness_x"],
        thickness_y=params["thickness_y"],
        allow_stratified_x=True,
    )
    sources = [
        GuidedSource.pulse(
            sol,
            er,
            order=j,
            frequency_hz=params["frequency_hz"],
            sigma_hz=params["sigma_hz"],
            delay_s=params["delay_s"],
            start=params["source_index"],
            amplitude=amp,
        )
        for j, amp in enumerate((1.0, 0.7j))
    ]
    # Each actual source must pass the same PML aperture qualification as
    # independent columns; no source is added inside absorbing cells.
    drives = [GuidedPMLDrive(source, pml) for source in sources]
    mi = GuidedMonitor(sol, basis, params["left_plane"])
    mo = GuidedMonitor(sol, basis, params["right_plane"])
    contour = ContourMonitor(
        grid,
        pol,
        params["left_plane"],
        params["right_plane"],
        params["thickness_y"] + 1,
        grid.ny - params["thickness_y"] - 1,
        params["frequency_hz"],
    )
    state = pml.initial_state()

    # Same positive field norm used by M2 solely as a pulse-completion
    # indicator. This is not a conserved electromagnetic energy estimate.
    def norm(s):
        return sum(
            float(
                np.sum(
                    abs(a) ** 2
                    * (EPSILON0 * sol.epsilon_r[k] if k.startswith("E") else MU0)
                )
            )
            for k, a in s.fields.items()
        )

    peak = 0.0
    for i in range(params["steps"]):
        corrections = [source.corrections(state) for source in sources]
        h0, e0 = corrections[0]
        h = {k: sum(hh[k] for hh, _ in corrections) for k in h0}
        e = {k: sum(ee[k] for _, ee in corrections) for k in e0}
        for k, a in tuple(h.items()) + tuple(e.items()):
            a[pml.active_mask(k)] = 0.0
        nxt = pml.step(state, magnetic_correction=h, electric_correction=e)
        mi.record(state, nxt)
        mo.record(state, nxt)
        contour.record(state, nxt)
        if i % 32 == 0:
            peak = max(peak, norm(nxt))
        state = nxt
    a, b = mi.spectrum(), mo.spectrum()
    incident = np.r_[a.forward / gauge, b.backward / gauge]
    outgoing = np.r_[a.backward / gauge, b.forward / gauge]
    stagger_factor = np.array(
        [
            math.cos(m.beta_rad_m * grid.dx / 2)
            * math.cos(math.pi * m.frequency_hz * grid.dt)
            for m in basis.modes
        ]
    )
    raw_incidence = float(stagger_factor @ (a.forward_power_w_m + b.backward_power_w_m))
    if raw_incidence <= 1e-5:
        raise ValueError("combined incident power below declared measurement floor")
    flux = contour.spectrum()
    raw_in = float(stagger_factor @ (a.forward_power_w_m - a.backward_power_w_m))
    raw_out = float(stagger_factor @ (b.forward_power_w_m - b.backward_power_w_m))
    lateral = flux.lateral_outward / raw_incidence
    signed_x = (
        (flux.right_plus_x - raw_out) - (flux.left_plus_x - raw_in)
    ) / raw_incidence
    corrected = float(
        np.sum(abs(outgoing) ** 2) / np.sum(abs(incident) ** 2) + lateral + signed_x
    )
    return (
        incident,
        outgoing,
        abs(flux.outward / raw_incidence),
        max(d.max_discarded_fraction for d in drives),
        abs(corrected - 1),
        float(lateral),
        float(signed_x),
        norm(state) / max(peak, np.finfo(float).tiny),
    )


def asymmetric_mdm(config: MdmConfig) -> MixedDevice:
    """Actual zero-start pulse scattering in both directions, all mode inputs.

    Use M2's independent closed flux contour, not a power-deficit-inferred
    radiation estimator. The signed x nonmodal residual is kept separately.
    The verified reference shifted device is TM_z. TE_z may require wider
    cladding and is never allowed to bypass the guided-source aperture gate.
    The identical material profiles at both physical reference planes allow
    canonical gauge transformation for all incident/reflected/output modes.
    """
    g, er, cells, params = config.device_geometry()
    basis = discrete_guide_basis(g, config.polarization, er, config.frequency_hz)
    if tuple(m.order for m in basis.modes) != (0, 1):
        raise ValueError("two well-confined input/output modes required")
    result = device_s_matrix(g, config.polarization, cells, **params)
    if result.ports != (("left", 0), ("left", 1), ("right", 0), ("right", 1)):
        raise ValueError("unexpected port order")
    q = np.array([guided_phase_gauge((basis,), j)[0] for j in (0, 1)] * 2)
    # Raw modal coordinates -> canonical output/input transformation.
    s = result.s * q[None, :] / q[:, None]
    cols = result.columns
    inc, out, raw_error, aperture, corrected, lateral, signed_x, residual = (
        _mixed_launch(g, config.polarization, er, cells, params, basis, q[:2])
    )
    prediction = s @ inc
    error = np.linalg.norm(out - prediction) / np.linalg.norm(out)
    return MixedDevice(
        s,
        result.ports,
        float(np.max(abs(s - s.T))),
        float(max(abs(s[3, 0]) ** 2, abs(s[2, 1]) ** 2)),
        max(c.raw_balance_error for c in cols),
        max(abs(c.corrected_guided_plus_raw_radiation - 1) for c in cols),
        np.array([c.lateral_raw_fraction for c in cols]),
        np.array([c.unassigned_x_raw_fraction for c in cols]),
        max(c.spurious_incoming_guided_fraction for c in cols),
        max(c.final_field_energy_fraction for c in cols),
        max(aperture, max(c.aperture_discarded_fraction for c in cols)),
        inc,
        out,
        prediction,
        float(error),
        float(raw_error),
        corrected,
        lateral,
        signed_x,
        residual,
    )


def _jsonable(value):
    """JSON representation with explicit complex coordinate pairs."""
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


def mdm_report(config: MdmConfig, *, straight_only=False):
    """JSON-safe experiment report with inspectable raw complex coordinates.

    Report scheduled and independently measured input powers, output mean
    line power (W/m), and energy per coherent recurrence. Insertion loss and crosstalk use the common receiver power
    definitions. Crosstalk is measured with independent single-mode control,
    not interpreted as the other intentionally launched signal.
    """
    import hashlib
    import sys
    from dataclasses import asdict
    from importlib import metadata
    from pathlib import Path

    src = Path(__file__).resolve().parent
    digests = {
        f: hashlib.sha256((src / f).read_bytes()).hexdigest()
        for f in (
            "mdm.py",
            "receiver.py",
            "waveguide_ports.py",
            "waveguide_device.py",
            "fdtd/yee.py",
            "fdtd/pml.py",
            "reference/slab.py",
        )
    }
    x = straight_mdm(config)
    grid, er = config.straight_geometry()
    spectral = SpectralGrid(x.frequencies_hz)
    desired = np.sum(abs(x.measured_simultaneous[-1]) ** 2, axis=-1)
    scheduled_launch = np.sum(abs(x.source_coefficients) ** 2, axis=-1)
    launch = np.array(
        [np.sum(abs(x.measured_independent[j, 0, j]) ** 2) for j in (0, 1)]
    )
    channels = []
    for j in (0, 1):
        # The cross-mode energy uses exactly the same single-mode launch
        # and its desired independent received power.
        want = float(np.sum(abs(x.measured_independent[j, -1, j]) ** 2))
        unwanted = float(np.sum(abs(x.measured_independent[j, -1, 1 - j]) ** 2))
        channels.append(
            {
                "mode_order": j,
                "launch_mean_power_w_m": float(launch[j]),
                "scheduled_launch_mean_power_w_m": float(scheduled_launch[j]),
                "received_simultaneous_mean_power_w_m": float(desired[j]),
                "received_independent_mean_power_w_m": want,
                "received_unwanted_mean_power_w_m": unwanted,
                "launch_period_energy_j_m": float(launch[j] * spectral.period_s),
                "received_period_energy_j_m": float(desired[j] * spectral.period_s),
                "group_delay_s": float(x.group_delay_s[j]),
                "continuum_group_delay_s": float(x.continuum_delay_s[j]),
                "metrics": power_metrics(float(launch[j]), want, unwanted),
            }
        )
    report = {
        "schema": "footonics.mdm.v1",
        "configuration": asdict(config),
        "provenance": {
            "package_version": metadata.version("footonics"),
            "python_version": sys.version,
            "numpy_version": np.__version__,
            "source_sha256": digests,
        },
        "units": {
            "length": "m",
            "frequency": "Hz",
            "delay": "s",
            "modal_amplitude": "sqrt(W/m)",
            "line_power": "W/m",
            "period_energy": "J/m",
        },
        "straight": {
            **asdict(x),
            "passed": x.passed,
            "channels": channels,
            "reported_power_floor_w_m": 1e-18,
            "phase_convention": "exp(i beta x - i omega t); canonical per-mode across-frequency gauge; absolute local reference planes retained",
            "differential_delay_s": x.differential_delay_s,
            "continuum_differential_delay_s": x.continuum_differential_delay_s,
            "differential_delay_relative_error": abs(
                x.differential_delay_s / x.continuum_differential_delay_s - 1
            ),
            "geometry": {
                "nx": grid.nx,
                "ny": grid.ny,
                "dx_m": grid.dx,
                "dy_m": grid.dy,
                "dt_s": grid.dt,
                "core_width_m": config.width_m,
                "indices": [1.0, 1.5, 1.0],
                "cladding_width_m": (len(er) * grid.dy - config.width_m) / 2,
                "source_x_m": 2 * grid.dx,
                "source_end_x_m": (grid.nx - 2) * grid.dx,
                "period_s": spectral.period_s,
                "window_steps": 64 * 3 * config.cells_per_wavelength,
                "window_start_s": 0.0,
                "boundary": "periodic two-plane initialized reference",
            },
            "gates": {
                "unwanted_fraction": 0.01,
                "energy_relative_error": 0.02,
                "simultaneous_relative_complex_error": 0.02,
                "backward_fraction": 0.01,
                "beat_probe_relative_error": 0.02,
                "beat_length_relative_error": 0.05,
                "per_mode_delay_relative_error": 0.05,
                "per_line_input_power_floor_w_m": _STRAIGHT_LINE_POWER_FLOOR_W_M,
                "per_line_complex_relative_error": _STRAIGHT_COMPLEX_RELATIVE_LIMIT,
                "per_line_power_relative_error": _STRAIGHT_POWER_RELATIVE_LIMIT,
                "phase_fit_required_usable_count": len(x.frequencies_hz),
            },
            "independent_spectral_fidelity_passed": x.independent_spectral_fidelity.passed,
            "simultaneous_spectral_fidelity_passed": x.simultaneous_spectral_fidelity.passed,
            "phase_distortion_note": "Reported shape distortion relative to a single linear delay; physical dispersion is retained, not an additional rigid-delay gate.",
            "differential_delay_warning": "A difference of two similar transit times is more sensitive than each transit time separately; report its actual refinement error rather than implying it meets the individual delay gate.",
        },
        "scope": "Two guided scalar-polarization modes, nondispersive lossless dielectric; not full-vector 3D or PDM.",
    }
    print(
        "straight pass:",
        x.passed,
        "delay(s):",
        x.group_delay_s,
        "differential delay(s):",
        x.differential_delay_s,
        flush=True,
    )
    if not straight_only:
        y = asymmetric_mdm(config)
        dg, _, _, params = config.device_geometry()
        report["asymmetric"] = {
            **asdict(y),
            "passed": y.passed,
            "s_power": abs(y.s) ** 2,
            "measurement_scope": "Finite zero-start pulses; S, conversion and contour are measured at their center frequency only. Not a calibrated broadband asymmetric device response.",
            "geometry": {
                "nx": dg.nx,
                "ny": dg.ny,
                "dx_m": dg.dx,
                "dy_m": dg.dy,
                "dt_s": dg.dt,
                "core_width_m": config.width_m,
                "shift_m": config.wavelength_m / 8,
                "section_m": [5 * config.wavelength_m, 7 * config.wavelength_m],
                "indices": [1.0, 1.5, 1.0],
                "params": params,
                "tones": 41,
                "simultaneous_source_amplitudes": {
                    "real": [1.0, 0.0],
                    "imag": [0.0, 0.7],
                },
                "boundary": "stratified matched split-field PML outside closed flux rectangle",
            },
            "gates": {
                "reciprocity_complex_error": 0.02,
                "cross_modal_power_minimum": 1e-3,
                "raw_balance_error": 0.02,
                "corrected_balance_error": 0.02,
                "spurious_incoming_fraction": 0.01,
                "final_field_residual": 0.005,
                "aperture_discarded_fraction": 1e-6,
                "simultaneous_complex_error": 0.02,
                "simultaneous_raw_balance_error": 0.02,
                "simultaneous_corrected_balance_error": 0.02,
                "simultaneous_field_residual": 0.005,
            },
        }
        print(
            "asymmetric pass:",
            y.passed,
            "cross power:",
            y.cross_power,
            "reciprocity:",
            y.reciprocity_error,
            flush=True,
        )
    report["passed"] = bool(x.passed and (straight_only or y.passed))
    return _jsonable(report)


def main():
    """Run and export actual MDM verification, not only nominal configuration."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cells-per-wavelength", type=int, default=16)
    parser.add_argument(
        "--polarization",
        choices=("TM_z", "TE_z"),
        default="TM_z",
        help="TM_z shifted device reference; TE_z straight validation (shifted run may require extra cladding)",
    )
    parser.add_argument("--extra-cladding", type=int, default=0)
    parser.add_argument("--straight-only", action="store_true")
    args = parser.parse_args()
    c = MdmConfig(
        cells_per_wavelength=args.cells_per_wavelength,
        polarization=args.polarization,
        extra_cladding_wavelengths=args.extra_cladding,
    )
    report = mdm_report(c, straight_only=args.straight_only)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
