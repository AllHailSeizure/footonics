"""Calibrated coherent modal channels, with explicit SI and phase convention.

A line coefficient is the peak complex modal amplitude (sqrt(W/m) after
unit-power normalization), with exp(-i omega t). For a commensurate
uniform grid the envelope is sum_k a_k exp(-i 2 pi (f_k-f_c)t). Its period
is 1/df, mean power sum |a_k|^2, energy per period in J/m. No assumed BER,
no power addition for overlapping coherent signals, and no interpolation
over missing/calibration-rejected spectral bins.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .waveguide_ports import guided_phase_gauge


@dataclass(frozen=True)
class Channel:
    """Explicit named physical modal port (x is meters, frequency is Hz)."""

    channel_id: str
    port: str
    polarization: str
    order: int
    reference_x_m: float
    direction: str = "forward"

    def __post_init__(self):
        if not isinstance(self.channel_id, str) or not self.channel_id.strip():
            raise ValueError("channel ID required")
        if not isinstance(self.port, str) or not self.port.strip():
            raise ValueError("port ID required")
        if self.polarization not in ("TM_z", "TE_z"):
            raise ValueError("unsupported polarization")
        if (
            isinstance(self.order, bool)
            or not isinstance(self.order, int)
            or self.order < 0
        ):
            raise ValueError("nonnegative integer mode order required")
        if not math.isfinite(self.reference_x_m):
            raise ValueError("finite reference plane required")
        if self.direction not in ("forward", "backward"):
            raise ValueError("invalid direction")


def _readonly(value, dtype):
    a = np.array(value, dtype=dtype, copy=True)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite channel samples")
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class SpectralGrid:
    """Uniform physical tones and their exact periodic baseband samples."""

    frequencies_hz: np.ndarray

    def __post_init__(self):
        f = _readonly(self.frequencies_hz, float)
        if f.ndim != 1 or f.size < 2 or np.any(f <= 0):
            raise ValueError("at least two positive frequencies required")
        df = (f[-1] - f[0]) / (f.size - 1)
        if df <= 0 or not np.allclose(np.diff(f), df, rtol=1e-9, atol=0):
            raise ValueError("uniform increasing frequency grid required")
        object.__setattr__(self, "frequencies_hz", f)

    @property
    def spacing_hz(self):
        return (self.frequencies_hz[-1] - self.frequencies_hz[0]) / (
            len(self.frequencies_hz) - 1
        )

    @property
    def carrier_hz(self):
        return self.frequencies_hz[len(self.frequencies_hz) // 2]

    @property
    def period_s(self):
        return 1 / self.spacing_hz

    def times_s(self, samples=None):
        n = len(self.frequencies_hz) if samples is None else samples
        if (
            isinstance(n, bool)
            or not isinstance(n, int)
            or n < len(self.frequencies_hz)
        ):
            raise ValueError("envelope sampling below Nyquist/invalid sample count")
        return np.arange(n) * self.period_s / n

    def envelope(self, amplitudes, samples=None):
        a = _readonly(amplitudes, complex)
        if a.shape != self.frequencies_hz.shape:
            raise ValueError("one coefficient per frequency required")
        t = self.times_s(samples)
        n = t.size
        # Bin order for numpy.fft.fft, which uses physical exp(-i wt).
        bins = np.arange(a.size) - a.size // 2
        spectrum = np.zeros(n, complex)
        spectrum[bins % n] = a
        return t, np.fft.fft(spectrum)

    def window_leakage(self, dt_s, steps):
        """Worst row-sum of cross-tone/conjugate DFT leakage for a real field.

        Rectangular, samples t_j=t0+j*dt; magnitudes independent of t0.
        The diagonal desired response is exactly one. No window assumption
        is inferred from merely having the requested frequency samples.
        """
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("positive finite timestep required")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
            raise ValueError("at least two integer samples required")
        f = self.frequencies_hz
        if f[-1] * dt_s >= 0.5:
            raise ValueError("physical tone exceeds temporal Nyquist")

        def response(delta):
            x = delta * dt_s
            return abs(np.sinc(steps * x) / np.sinc(x))

        diff = response(f[:, None] - f[None, :])
        np.fill_diagonal(diff, 0)
        image = response(f[:, None] + f[None, :])
        return float(np.max(np.sum(diff + image, axis=1)))


@dataclass(frozen=True)
class ReceivedBand:
    channel: Channel
    grid: SpectralGrid
    amplitudes_sqrt_w_m: np.ndarray
    phase_gauge: np.ndarray
    window_start_s: float
    window_dt_s: float
    window_steps: int
    window_leakage_bound: float

    def __post_init__(self):
        a = _readonly(self.amplitudes_sqrt_w_m, complex)
        q = _readonly(self.phase_gauge, complex)
        if a.shape != self.grid.frequencies_hz.shape or q.shape != a.shape:
            raise ValueError("coefficient/gauge shape mismatch")
        if not np.allclose(abs(q), 1, atol=1e-12, rtol=0):
            raise ValueError("gauge must be unit magnitude")
        if not math.isfinite(self.window_start_s):
            raise ValueError("finite start time required")
        calculated = self.grid.window_leakage(self.window_dt_s, self.window_steps)
        if not math.isclose(
            calculated, self.window_leakage_bound, rel_tol=1e-9, abs_tol=1e-14
        ):
            raise ValueError("window leakage metadata mismatch")
        object.__setattr__(self, "amplitudes_sqrt_w_m", a)
        object.__setattr__(self, "phase_gauge", q)

    @property
    def line_power_w_m(self):
        return abs(self.amplitudes_sqrt_w_m) ** 2

    @property
    def mean_power_w_m(self):
        return float(np.sum(self.line_power_w_m))

    @property
    def period_energy_j_m(self):
        return self.mean_power_w_m * self.grid.period_s

    def envelope(self, samples=None):
        return self.grid.envelope(self.amplitudes_sqrt_w_m, samples)


def receive_modal_band(
    channel, bases, spectra, *, window_start_s, window_steps, max_window_leakage=1e-3
):
    """Calibrate raw modal coefficients without modifying physical spectral phase.

    Caller must supply spectra formed over the same contiguous rectangular Yee
    window, using those exact raw bases, at the stated local reference plane.
    Recorded spectra must all carry matching reference-plane and window
    provenance, including the caller's claimed start, count and timestep.
    Only wholly external phasors (all windows absent) may rely on caller-
    supplied metadata. Any supplied plane must agree with the channel.
    Max row-sum leakage limits direct DFT; for nonorthogonal windows obtain a
    suitably calibrated estimate separately rather than silently interpreting it.
    """
    bases, spectra = tuple(bases), tuple(spectra)
    if len(bases) != len(spectra) or len(bases) < 2:
        raise ValueError("one measured spectrum per basis required")
    if any(b.polarization != channel.polarization for b in bases):
        raise ValueError("channel/basis polarization mismatch")
    grid = SpectralGrid(np.asarray([b.frequency_hz for b in bases]))
    dt = bases[0].grid.dt
    windows = tuple(s.window for s in spectra)
    if any(w is not None for w in windows) and any(
        w is None
        or w.dt_s != dt
        or w.sample_count != window_steps
        or float(w.start_step) * dt != window_start_s
        for w in windows
    ):
        raise ValueError("recorded observation window mismatch")
    if any(
        (s.window is not None and s.reference_x_m is None)
        or (
            s.reference_x_m is not None
            and not math.isclose(
                s.reference_x_m, channel.reference_x_m, rel_tol=1e-12, abs_tol=0
            )
        )
        for s in spectra
    ):
        raise ValueError("recorded reference plane mismatch")
    leakage = grid.window_leakage(dt, window_steps)
    if not math.isfinite(max_window_leakage) or not 0 <= max_window_leakage <= 0.01:
        raise ValueError("invalid leakage gate")
    if leakage > max_window_leakage:
        raise ValueError(f"window leakage {leakage:g} exceeds calibrated bound")
    q = guided_phase_gauge(bases, channel.order)
    raw = []
    for b, s in zip(bases, spectra):
        if s.frequency_hz != b.frequency_hz or s.mode_orders != tuple(
            m.order for m in b.modes
        ):
            raise ValueError("spectrum/basis frequency or modal order mismatch")
        vector = s.forward if channel.direction == "forward" else s.backward
        if np.asarray(vector).shape != (len(s.mode_orders),):
            raise ValueError("invalid modal spectrum")
        raw.append(vector[s.mode_orders.index(channel.order)])
    return ReceivedBand(
        channel, grid, np.asarray(raw) / q, q, window_start_s, dt, window_steps, leakage
    )


def receive_monitor(channel, monitor, bases, *, max_window_leakage=1e-3):
    """Read actual monitor spectra and validate its plane and window metadata."""
    times = monitor.times_s
    if times.size < 2 or not math.isclose(
        channel.reference_x_m,
        monitor.x_index * monitor.grid.dx,
        rel_tol=1e-12,
        abs_tol=0,
    ):
        raise ValueError("monitor reference plane/window mismatch")
    bases = tuple(bases)
    return receive_modal_band(
        channel,
        bases,
        [monitor.spectrum(b) for b in bases],
        window_start_s=float(times[0]),
        window_steps=len(times),
        max_window_leakage=max_window_leakage,
    )


def coherent_sum(amplitudes):
    """Add field amplitudes, not powers, for mutually coherent contributions."""
    a = _readonly(amplitudes, complex)
    if a.ndim != 2 or not all(a.shape):
        raise ValueError("nonempty contributions by frequency matrix required")
    return np.sum(a, axis=0)


def incoherent_power(amplitudes):
    """Mean line powers for mutually incoherent (uncorrelated phase) signals.

    This is an explicit statistical average, not the instantaneous result
    of a coherent simulation. Do not use it for phase-locked MDM channels.
    """
    a = _readonly(amplitudes, complex)
    if a.ndim != 2 or not all(a.shape):
        raise ValueError("nonempty contributions by frequency matrix required")
    return np.sum(abs(a) ** 2, axis=0)


@dataclass(frozen=True)
class BandTransfer:
    usable: np.ndarray
    amplitude: np.ndarray
    power_ratio: np.ndarray


def calibrated_band_transfer(
    reference, observed, *, floor_w_m=1e-18, relative_floor=1e-6
):
    """Local complex output/input; invalid incident bins are explicit NaN.

    Both measurements need an identical frequency grid and observation window.
    Ports/modes may differ (e.g. cross-mode crosstalk); their local canonical
    gauge and physical reference planes are retained, never silently deembedded.
    """
    if not np.array_equal(reference.grid.frequencies_hz, observed.grid.frequencies_hz):
        raise ValueError("transfer frequency grid mismatch")
    if (reference.window_start_s, reference.window_dt_s, reference.window_steps) != (
        observed.window_start_s,
        observed.window_dt_s,
        observed.window_steps,
    ):
        raise ValueError("transfer observation window mismatch")
    if not math.isfinite(floor_w_m) or floor_w_m <= 0:
        raise ValueError("positive floor required")
    if not math.isfinite(relative_floor) or not 0 <= relative_floor <= 1:
        raise ValueError("relative floor must lie in [0,1]")
    power = reference.line_power_w_m
    good = power >= max(floor_w_m, float(np.max(power)) * relative_floor)
    amplitude = np.full(power.shape, complex(np.nan, np.nan))
    amplitude[good] = (
        observed.amplitudes_sqrt_w_m[good] / reference.amplitudes_sqrt_w_m[good]
    )
    ratios = abs(amplitude) ** 2
    for a in (good, amplitude, ratios):
        a.setflags(write=False)
    return BandTransfer(good, amplitude, ratios)


def power_metrics(launched_w_m, desired_w_m, unwanted_w_m, *, floor_w_m=1e-18):
    """Return explicit power ratios/dB; below-floor quantities are unqualified.

    Unwanted power must come from an independently measured channel, not
    unexplained signed flux residual. No clipping to floor or invented BER.
    """
    if not math.isfinite(floor_w_m) or floor_w_m <= 0:
        raise ValueError("positive floor required")
    launch, desired, unwanted = launched_w_m, desired_w_m, unwanted_w_m
    if not all(math.isfinite(p) and p >= 0 for p in (launch, desired, unwanted)):
        raise ValueError("finite nonnegative measured powers required")
    ratio = desired / launch if launch >= floor_w_m else None
    xt = unwanted / desired if desired >= floor_w_m else None
    return {
        "transmission": ratio,
        "insertion_loss_db": -10 * math.log10(ratio)
        if ratio is not None and desired >= floor_w_m
        else None,
        "crosstalk_ratio": xt,
        "crosstalk_db": 10 * math.log10(xt)
        if xt is not None and unwanted >= floor_w_m
        else None,
        "unwanted_below_floor": unwanted < floor_w_m,
        "desired_below_floor": desired < floor_w_m,
        "launch_usable": launch >= floor_w_m,
    }


def compare_waveforms(grid, launched, received, *, floor_w_m=1e-18):
    """Phase-slope delay and shape distortion on a contiguous usable band.

    The delay is only identifiable modulo the tone period; report centered
    principal delay from unwrapped relative phase and reject weak/gapped bands.
    Distortion is normalized complex residual over the same qualified bins
    after fitting constant gain and this physical linear phase, not a
    rephasing of individual coefficients. Coverage reports how much total
    measured line power remains inside the fitted band.
    """
    a, b = _readonly(launched, complex), _readonly(received, complex)
    if a.shape != grid.frequencies_hz.shape or b.shape != a.shape:
        raise ValueError("frequency/coefficient mismatch")
    if not math.isfinite(floor_w_m) or floor_w_m <= 0:
        raise ValueError("positive floor required")
    usable = np.flatnonzero((abs(a) ** 2 >= floor_w_m) & (abs(b) ** 2 >= floor_w_m))
    if len(usable) < 3 or np.any(np.diff(usable) != 1):
        raise ValueError("need at least three contiguous usable frequencies")
    x = (grid.frequencies_hz[usable] - grid.carrier_hz) / grid.spacing_hz
    phase = np.unwrap(np.angle(b[usable] / a[usable]))
    slope = np.polyfit(x, phase, 1)[0]
    delay = slope / (2 * math.pi * grid.spacing_hz)
    aligned = a[usable] * np.exp(
        2j * math.pi * (grid.frequencies_hz[usable] - grid.carrier_hz) * delay
    )
    observed = b[usable]
    gain = np.vdot(aligned, observed) / np.vdot(aligned, aligned)
    distortion = float(
        np.linalg.norm(observed - gain * aligned) / np.linalg.norm(observed)
    )
    launch_coverage = float(np.sum(abs(a[usable]) ** 2) / np.sum(abs(a) ** 2))
    received_coverage = float(np.sum(abs(observed) ** 2) / np.sum(abs(b) ** 2))
    return {
        "delay_s": float(delay),
        "delay_period_s": grid.period_s,
        "complex_gain": complex(gain),
        "normalized_distortion": distortion,
        "usable_bins": tuple(int(i) for i in usable),
        "launch_usable_power_fraction": launch_coverage,
        "received_usable_power_fraction": received_coverage,
    }
