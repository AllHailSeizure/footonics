"""Exact Yee-discrete straight-guide modes, directional excitation and ports.

Use a periodic transverse grid with matching uniform edge cladding. The
frequency-domain Yee operators use omega_eff=2*sin(omega*dt/2)/dt and
beta_eff=2*sin(beta*dx/2)/dx. Field profiles are on their native y offsets,
at a common x/time phase reference. This is distinct from the semi-discrete
PEC reference in waveguide.py and does not model a leaky/radiative port.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from .fdtd import C0, EPSILON0, MU0, Grid2D, Yee2D
from .fdtd.yee import CFL_SAFETY_FACTOR
from .waveguide import _profile, _cladding_cells, _unresolved_identity_indices
from .sources import _finite, _positive, _index, _OFFSETS


def guide_permittivity(grid: Grid2D, polarization: str, epsilon_r):
    """Grid-aligned y-cell dielectric profile, uniform along x."""
    er = _profile(epsilon_r)
    if grid.boundary != "periodic" or er.size != grid.ny:
        raise ValueError("guide requires a periodic grid and ny cell samples")
    ev = 0.5 * er + 0.5 * np.roll(er, 1)
    if polarization == "TM_z":
        fields = {"Ez": ev}
    elif polarization == "TE_z":
        fields = {"Ex": ev, "Ey": er}
    else:
        raise ValueError("polarization must be TM_z or TE_z")
    return {
        k: np.broadcast_to(v[None, :], grid.shape(k)).copy() for k, v in fields.items()
    }


def _freeze(a):
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class DiscreteGuideMode:
    order: int
    polarization: str
    frequency_hz: float
    beta_rad_m: float
    beta_eff_rad_m: float
    omega_eff_rad_s: float
    cladding_decay_lengths: tuple[float, float]
    relative_residual: float
    fields: Mapping[str, np.ndarray]

    @property
    def electric(self):
        return self.fields["Ez" if self.polarization == "TM_z" else "Ey"]

    @property
    def magnetic(self):
        return -self.fields["Hy"] if self.polarization == "TM_z" else self.fields["Hz"]


@dataclass(frozen=True)
class DiscreteGuideBasis:
    """Individually usable modes and order IDs with unresolved identity."""

    grid: Grid2D
    polarization: str
    epsilon_r: np.ndarray
    frequency_hz: float
    modes: tuple[DiscreteGuideMode, ...]
    unresolved_identity_orders: tuple[int, ...] = ()

    def select(self, order):
        if isinstance(order, (bool, np.bool_)) or not isinstance(
            order, (int, np.integer)
        ):
            raise ValueError("mode order must be an integer")
        for m in self.modes:
            if m.order == order:
                return m
        if order in self.unresolved_identity_orders:
            raise ValueError(f"mode order {order} has unresolved individual identity")
        raise ValueError(f"mode order {order} is not a qualified guided Yee mode")


def discrete_guide_basis(grid, polarization, epsilon_r, frequency_hz):
    """Resolve qualified bound modes for the actual periodic Yee grid.

    Rejects asymmetric periodic seam, below-light-line and aliased beta, and
    candidate modes with <5 discrete e-foldings in either edge cladding or
    relative eigensystem residual >1e-10. Adjacent candidates whose numerical
    eigenvalue uncertainty intervals overlap are not individually selectable;
    their original order numbers remain in unresolved_identity_orders. This
    does not assert absence of physical bound states. No outgoing radiation basis.
    """
    er = _profile(epsilon_r)
    if grid.boundary != "periodic" or er.size != grid.ny or er[0] != er[-1]:
        raise ValueError("periodic guide requires ny samples and equal edge cladding")
    vmax = C0 / math.sqrt(float(np.min(er)))
    cfl = (1 / math.hypot(1 / grid.dx, 1 / grid.dy)) / vmax
    if grid.dt >= cfl or grid.dt > CFL_SAFETY_FACTOR * cfl:
        raise ValueError("guide grid violates CFL")
    f = _positive(frequency_hz, "frequency_hz")
    if f * grid.dt >= 0.5 or not math.isfinite(f * grid.dt):
        raise ValueError("tone outside temporal Nyquist")
    omega_eff = 2 * math.sin(math.pi * f * grid.dt) / grid.dt
    q0 = omega_eff * grid.dy / C0
    ev = 0.5 * er + 0.5 * np.roll(er, 1)
    n = er.size
    eye = np.eye(n)
    forward = np.roll(eye, -1, axis=0) - eye
    backward = eye - np.roll(eye, 1, axis=0)
    if polarization == "TM_z":
        a = -forward.T @ forward + np.diag(q0 * q0 * ev)
        b = np.ones(n)
    elif polarization == "TE_z":
        a = -backward.T @ (backward / ev[:, None]) + q0 * q0 * eye
        b = 1 / er
    else:
        raise ValueError("polarization must be TM_z or TE_z")
    scale = 1 / np.sqrt(b)
    sym = scale[:, None] * a * scale[None, :]
    if not np.isfinite(sym).all():
        raise ValueError("nonfinite Yee eigenproblem")
    sym = 0.5 * sym + 0.5 * sym.T
    vals, vecs = np.linalg.eigh(sym)
    if not np.isfinite(vals).all():
        raise ValueError("Yee eigenproblem returned nonfinite eigenvalues")
    lower = q0 * q0 * er[0]
    upper = q0 * q0 * max(er)
    margin = 64 * np.finfo(float).eps * max(1.0, upper)
    left, right = _cladding_cells(er)
    modes = []
    unresolved_orders = []
    candidates = (lower + margin < vals) & (vals <= upper + margin)
    unresolved_identity = _unresolved_identity_indices(sym, vals, vecs, candidates)
    order = 0
    if left < n:
        for i in range(n - 1, -1, -1):
            q2 = float(vals[i])
            if not lower + margin < q2 <= upper + margin:
                continue
            this_order = order
            order += 1
            beta_eff = math.sqrt(q2) / grid.dy
            arg = beta_eff * grid.dx / 2
            if not 0 < arg < 1:
                continue
            beta = 2 * math.asin(arg) / grid.dx
            decay = 2 * math.asinh(math.sqrt(q2 - lower) / 2)
            lengths = (left * decay, right * decay)
            if min(lengths) < 5:
                continue
            u = scale * vecs[:, i]
            u /= max(abs(u))
            if u[np.argmax(abs(u))] < 0:
                u = -u
            res = float(
                np.linalg.norm(a @ u - q2 * b * u)
                / max(
                    np.linalg.norm(a @ u) + np.linalg.norm(q2 * b * u),
                    np.finfo(float).tiny,
                )
            )
            if not math.isfinite(res) or res > 1e-10:
                continue
            if i in unresolved_identity:
                unresolved_orders.append(this_order)
                continue
            if polarization == "TM_z":
                fields = {
                    "Ez": u.astype(complex),
                    "Hx": -1j * (forward @ u) / (grid.dy * omega_eff * MU0),
                    "Hy": -beta_eff * u.astype(complex) / (omega_eff * MU0),
                }
                power = -0.5 * grid.dy * np.vdot(fields["Hy"], fields["Ez"]).real
            else:
                fields = {
                    "Hz": u.astype(complex),
                    "Ex": 1j * (backward @ u) / (grid.dy * omega_eff * EPSILON0 * ev),
                    "Ey": beta_eff * u.astype(complex) / (omega_eff * EPSILON0 * er),
                }
                power = 0.5 * grid.dy * np.vdot(fields["Hz"], fields["Ey"]).real
            if not math.isfinite(power) or power <= 0:
                raise ValueError("Yee mode forward power not finite and positive")
            fields = MappingProxyType(
                {k: _freeze(v / math.sqrt(power)) for k, v in fields.items()}
            )
            modes.append(
                DiscreteGuideMode(
                    this_order,
                    polarization,
                    f,
                    beta,
                    beta_eff,
                    omega_eff,
                    lengths,
                    res,
                    fields,
                )
            )
    return DiscreteGuideBasis(
        grid, polarization, _freeze(er), f, tuple(modes), tuple(unresolved_orders)
    )


def guided_phase_gauge(bases, order):
    """Unit phasors mapping canonical coefficients into raw eigensolver bases.

    Anchor the central mode's first sample above 90% of its maximum
    tangential electric magnitude. Align each tone to that fixed profile,
    rejecting poor or competing modal identity rather than removing phase
    from the *signal*. Receiver raw coefficients are divided by these same
    unit phasors. The gauge is local to the same guide, grid and band.
    """
    bases = tuple(bases)
    if not bases:
        raise ValueError("empty mode band")
    central = bases[len(bases) // 2]
    if any(
        b.grid != central.grid
        or b.polarization != central.polarization
        or not np.array_equal(b.epsilon_r, central.epsilon_r)
        for b in bases
    ):
        raise ValueError("mode band must share grid, material and polarization")
    if any(a.frequency_hz >= b.frequency_hz for a, b in zip(bases, bases[1:])):
        raise ValueError("mode band frequencies must be strictly increasing")
    ref = central.select(order).electric
    peak = np.max(abs(ref))
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("invalid central mode profile")
    anchor = np.flatnonzero(abs(ref) >= 0.9 * peak)[0]
    ref = ref * np.conj(ref[anchor]) / abs(ref[anchor])
    ref = ref / np.linalg.norm(ref)
    factors = []
    for basis in bases:
        selected = basis.select(order)
        profile = selected.electric
        ov = np.vdot(ref, profile) / np.linalg.norm(profile)
        competing = max(
            (
                abs(np.vdot(ref, m.electric)) / np.linalg.norm(m.electric)
                for m in basis.modes
                if m.order != order
            ),
            default=0.0,
        )
        if not np.isfinite(ov) or abs(ov) < 0.5 or abs(ov) - competing < 0.1:
            raise ValueError("ambiguous mode identity across band")
        factors.append(np.conj(ov) / abs(ov))
    return _freeze(np.asarray(factors, dtype=complex))


def _check_stencil(solver, basis, i):
    if (
        not isinstance(solver, Yee2D)
        or solver.grid != basis.grid
        or solver.polarization != basis.polarization
    ):
        raise ValueError("basis and Yee solver grid/polarization mismatch")
    expected = guide_permittivity(solver.grid, solver.polarization, basis.epsilon_r)
    if any(
        not np.array_equal(a[i - 1 : i + 1], expected[k][i - 1 : i + 1])
        for k, a in solver.epsilon_r.items()
    ):
        raise ValueError("source/port guide material mismatch")


class GuidedSource:
    """One or two TFSF planes exciting selected Yee mode at each tone.

    A tone's amplitude has units sqrt(W/m); profiles are normalized to unit
    forward modal power. Multi-tone profiles are individually solved, not a
    fixed central-frequency approximation. For a packet the finite tone
    spacing implies recurrence; choose delay/window and source stop to avoid it.
    """

    def __init__(
        self, solver, epsilon_r, *, order, frequencies_hz, amplitudes, start, stop=None
    ):
        self.solver = solver
        self.grid = solver.grid
        self.polarization = solver.polarization
        self.start = _index(start, self.grid, "start")
        self.stop = None if stop is None else _index(stop, self.grid, "stop")
        if self.stop is not None and self.stop < self.start + 2:
            raise ValueError("stop must lie at least two cells beyond start")
        self.bases = tuple(
            discrete_guide_basis(self.grid, self.polarization, epsilon_r, f)
            for f in frequencies_hz
        )
        if not self.bases:
            raise ValueError("need at least one tone")
        if any(
            a.frequency_hz >= b.frequency_hz for a, b in zip(self.bases, self.bases[1:])
        ):
            raise ValueError("source tones must be strictly increasing")
        self.modes = tuple(b.select(order) for b in self.bases)
        self.amplitudes = np.array(amplitudes, dtype=complex, copy=True)
        if (
            self.amplitudes.shape != (len(self.modes),)
            or not np.isfinite(self.amplitudes).all()
        ):
            raise ValueError("one finite complex amplitude per tone")
        _check_stencil(solver, self.bases[0], self.start)
        if self.stop is not None:
            _check_stencil(solver, self.bases[0], self.stop)
        # Source and receiver use the identical deterministic modal reference.
        self.phase_gauge = guided_phase_gauge(self.bases, order)
        self.amplitudes *= self.phase_gauge
        self.amplitudes.setflags(write=False)
        self._omega = 2 * math.pi * np.array([m.frequency_hz for m in self.modes])
        self._beta = np.array([m.beta_rad_m for m in self.modes])
        self._fields = {
            k: np.stack([m.fields[k] for m in self.modes]) for k in solver.components
        }

    @classmethod
    def harmonic(
        cls, solver, epsilon_r, *, order, frequency_hz, start, stop=None, amplitude=1
    ):
        return cls(
            solver,
            epsilon_r,
            order=order,
            frequencies_hz=[frequency_hz],
            amplitudes=[amplitude],
            start=start,
            stop=stop,
        )

    @classmethod
    def pulse(
        cls,
        solver,
        epsilon_r,
        *,
        order,
        frequency_hz,
        sigma_hz,
        delay_s,
        start,
        stop=None,
        amplitude=1,
        tones=41,
    ):
        f = _positive(frequency_hz, "frequency_hz")
        s = _positive(sigma_hz, "sigma_hz")
        delay = _positive(delay_s, "delay_s")
        if (
            isinstance(tones, bool)
            or not isinstance(tones, int)
            or tones < 3
            or tones % 2 != 1
        ):
            raise ValueError("tones must be odd integer >=3")
        offsets = np.linspace(-6, 6, tones)
        freqs = f + s * offsets
        weights = np.exp(-0.5 * offsets**2)
        weights /= weights.sum()
        return cls(
            solver,
            epsilon_r,
            order=order,
            frequencies_hz=freqs,
            amplitudes=amplitude * weights * np.exp(2j * math.pi * freqs * delay),
            start=start,
            stop=stop,
        )

    def fields_at(self, component, x_indices, time_s):
        ox, _ = _OFFSETS[component]
        x = (np.asarray(x_indices) + ox - self.start) * self.grid.dx
        phase = self._beta[:, None] * x[None, :] - self._omega[:, None] * time_s
        return np.real(
            (self.amplitudes[:, None] * np.exp(1j * phase)).T @ self._fields[component]
        )

    def initial_state(self):
        """Exact steady or packet reference, not a zero-start launch."""
        if self.stop is None:
            raise ValueError("masked reference requires two planes")
        exp = guide_permittivity(self.grid, self.polarization, self.bases[0].epsilon_r)
        if any(not np.array_equal(a, exp[k]) for k, a in self.solver.epsilon_r.items()):
            raise ValueError("reference initialization requires uniform x guide")
        x = np.arange(self.grid.nx)
        mask = (x >= self.start) & (x < self.stop)
        fields = {
            k: self.fields_at(k, x, -self.grid.dt / 2 if k.startswith("H") else 0)
            * mask[:, None]
            for k in self.solver.components
        }
        return self.solver.initial_state(**fields)

    def corrections(self, state):
        n = state.step_index
        if (
            isinstance(n, (bool, np.bool_))
            or not isinstance(n, (int, np.integer))
            or n < 0
        ):
            raise ValueError("nonnegative integer Yee step required")
        t = n * self.grid.dt
        e, h, sign = (
            ("Ez", "Hy", 1) if self.polarization == "TM_z" else ("Ey", "Hz", -1)
        )
        dh = np.zeros(self.grid.shape(h))
        de = np.zeros(self.grid.shape(e))
        planes = [(self.start, -1)]
        if self.stop is not None:
            planes.append((self.stop, 1))
        for i, s in planes:
            dh[i - 1] = (
                s
                * sign
                * self.grid.dt
                / (MU0 * self.grid.dx)
                * self.fields_at(e, [i], t)[0]
            )
            de[i] = (
                s
                * sign
                * self.grid.dt
                / (EPSILON0 * self.solver.epsilon_r[e][i] * self.grid.dx)
                * self.fields_at(h, [i - 1], t + self.grid.dt / 2)[0]
            )
        return {h: dh}, {e: de}

    def step(self, solver, state):
        if solver is not self.solver:
            raise ValueError("source solver mismatch")
        dh, de = self.corrections(state)
        return solver.step(state, magnetic_correction=dh, electric_correction=de)

    def resolved_config(self):
        """Serializable guide geometry, plane references and tone phasors."""
        return {
            "start": self.start,
            "stop": self.stop,
            "polarization": self.polarization,
            "grid": {
                "nx": self.grid.nx,
                "ny": self.grid.ny,
                "dx_m": self.grid.dx,
                "dy_m": self.grid.dy,
                "dt_s": self.grid.dt,
            },
            "epsilon_r_cells": self.bases[0].epsilon_r.tolist(),
            "phase_gauge": "central-first-90-percent-electric-anchor-v1",
            "tones": [
                {
                    "order": m.order,
                    "frequency_hz": m.frequency_hz,
                    "beta_rad_m": m.beta_rad_m,
                    "gauge_real": float(q.real),
                    "gauge_imag": float(q.imag),
                    "amplitude_real_sqrt_w_m": float(a.real),
                    "amplitude_imag_sqrt_w_m": float(a.imag),
                }
                for m, a, q in zip(self.modes, self.amplitudes, self.phase_gauge)
            ],
        }


# A rectangular-window real-tone coefficient admits a conjugate image of
# this relative magnitude. Match the receiver's default leakage budget;
# at the bound the pure-CW power ratio error is at most 0.401% (see below).
CW_MAX_CONJUGATE_LEAKAGE = 1e-3


@dataclass(frozen=True)
class GuidedObservationWindow:
    """Actual contiguous Yee samples, at a common E/H time reference."""

    start_step: int
    sample_count: int
    dt_s: float

    def __post_init__(self):
        if (
            isinstance(self.start_step, (bool, np.bool_))
            or not isinstance(self.start_step, (int, np.integer))
            or self.start_step < 0
            or isinstance(self.sample_count, (bool, np.bool_))
            or not isinstance(self.sample_count, (int, np.integer))
            or self.sample_count < 2
            or not math.isfinite(self.dt_s)
            or self.dt_s <= 0
        ):
            raise ValueError("invalid guided observation window")

    def conjugate_leakage(self, frequency_hz):
        """Magnitude of the normalized rectangular response at twice f.

        |sin(pi*N*x)/(N*sin(pi*x))|, x = 2*f*dt, independent of
        the initial phase. This measures image leakage for a pure real CW
        signal, not leakage from other tones or a pulse's finite duration.
        """
        x = 2 * frequency_hz * self.dt_s
        if not 0 < x < 1:
            raise ValueError("CW tone must be strictly between DC and Nyquist")
        # Reduce near Nyquist to avoid dividing two nearly vanishing sinc
        # values. The magnitude is periodic in x and even for integer N.
        x = min(x, 1 - x)
        return float(abs(np.sinc(self.sample_count * x) / np.sinc(x)))


@dataclass(frozen=True)
class GuidedSpectrum:
    frequency_hz: float
    mode_orders: tuple[int, ...]
    forward: np.ndarray
    backward: np.ndarray
    forward_power_w_m: np.ndarray
    backward_power_w_m: np.ndarray
    raw_signed_power_w_m: float
    unassigned_raw_signed_power_w_m: float
    # None means externally supplied phasors, not recorded time samples.
    window: GuidedObservationWindow | None = None
    # Local x-plane in meters for monitor spectra; None for external phasors.
    reference_x_m: float | None = None


def decompose_guided(basis, electric, magnetic):
    """Flux overlaps at an x-plane from raw E and collocated signed H.

    Projection for unit-power modes: e=dy/2 <H_m,E>, h=dy/2 <E_m,H>/c_m
    where c_m=cos(beta dx/2)cos(omega dt/2). Then (e±h)/2 is directional
    amplitude. Net raw residual is not a separate radiative power measurement.
    Inputs are already-formed phasors; no time-window qualification is implied.
    """
    e = np.asarray(electric, dtype=complex)
    h = np.asarray(magnetic, dtype=complex)
    if (
        e.shape != (basis.grid.ny,)
        or h.shape != e.shape
        or not (np.isfinite(e).all() and np.isfinite(h).all())
    ):
        raise ValueError("finite plane phasors at each y sample required")
    forward = []
    backward = []
    raw_modal = 0.0
    for m in basis.modes:
        c = math.cos(m.beta_rad_m * basis.grid.dx / 2) * math.cos(
            math.pi * m.frequency_hz * basis.grid.dt
        )
        if c <= 0:
            raise ValueError("singular collocation factor")
        ep = 0.5 * basis.grid.dy * np.vdot(m.magnetic, e)
        hp = 0.5 * basis.grid.dy * np.vdot(m.electric, h) / c
        f = (ep + hp) / 2
        b = (ep - hp) / 2
        forward.append(f)
        backward.append(b)
        raw_modal += c * (abs(f) ** 2 - abs(b) ** 2)
    f = np.asarray(forward, dtype=complex)
    b = np.asarray(backward, dtype=complex)
    raw = float(0.5 * basis.grid.dy * np.vdot(h, e).real)
    if (
        not np.isfinite(f).all()
        or not np.isfinite(b).all()
        or not math.isfinite(raw - raw_modal)
    ):
        raise ValueError("nonfinite guided spectrum")
    return GuidedSpectrum(
        basis.frequency_hz,
        tuple(m.order for m in basis.modes),
        f,
        b,
        abs(f) ** 2,
        abs(b) ** 2,
        raw,
        raw - raw_modal,
    )


@dataclass(frozen=True)
class CalibratedModalTransfer:
    usable: bool
    amplitude: complex
    power_ratio: float
    cw_conjugate_leakage: float | None = None
    cw_relative_power_error_bound: float | None = None
    measurement: str = "cw"


def calibrated_modal_transfer(
    reference,
    observed,
    order,
    *,
    incident_floor_w_m=1e-18,
    reference_band_peak_w_m=None,
    relative_floor=1e-6,
    measurement="cw",
):
    """Reference-normalized forward coefficient with explicit incident floor.

    Reference/observed must be at the same frequency, same physical mode
    order and identical recorded observation windows (start step, sample
    count and step size). A band reference peak can be passed to enforce a
    relative floor across an independently measured band. Coefficient
    includes local plane-to-plane phase, not de-embedded phase.

    Default measurement="cw" rejects raw rectangular-window spectra whose
    conjugate-image leakage exceeds CW_MAX_CONJUGATE_LEAKAGE. The returned
    bound covers relative power-ratio error due solely to that image for
    stationary single-frequency fields and the real guided-port projection.
    It does not bound transients, other tones, or numerical solver error.
    CW measurements must carry recorded window provenance. For already-formed
    direct phasors from decompose_guided, explicitly use measurement="phasor";
    this compares the phasors algebraically without a measurement qualification
    or an error estimate.

    For finite pulses explicitly use measurement="pulse": the unmodified
    Fourier coefficients require matched windows, but CW leakage is not
    their error measure. Pulse completion and band validity are the caller's
    responsibility.
    """
    if reference.frequency_hz != observed.frequency_hz:
        raise ValueError("modal reference frequency mismatch")
    if order not in reference.mode_orders or order not in observed.mode_orders:
        raise ValueError("mode is not available in both spectra")
    floor = _positive(incident_floor_w_m, "incident_floor_w_m")
    relative = _finite(relative_floor, "relative_floor")
    if not 0 <= relative <= 1:
        raise ValueError("relative_floor must lie in [0,1]")
    if measurement not in ("cw", "pulse", "phasor"):
        raise ValueError("measurement must be cw, pulse or phasor")
    if reference.window != observed.window:
        raise ValueError("modal observation window mismatch")
    window = reference.window
    if measurement in ("cw", "pulse") and window is None:
        raise ValueError(
            f"{measurement} measurement requires recorded observation windows"
        )
    if measurement == "phasor" and window is not None:
        raise ValueError("phasor comparison requires externally supplied phasors")
    ri = reference.mode_orders.index(order)
    oi = observed.mode_orders.index(order)
    incident = float(reference.forward_power_w_m[ri])
    peak = (
        incident
        if reference_band_peak_w_m is None
        else _positive(reference_band_peak_w_m, "reference_band_peak_w_m")
    )
    leakage = None
    power_bound = None

    def unusable():
        return CalibratedModalTransfer(
            False,
            complex(float("nan"), float("nan")),
            float("nan"),
            leakage,
            power_bound,
            measurement,
        )

    if measurement == "cw" and window is not None:
        leakage = window.conjugate_leakage(reference.frequency_hz)
        if leakage > CW_MAX_CONJUGATE_LEAKAGE:
            return unusable()
        # For a pure tone the measured coefficient is A + image*A*,
        # hence each plane has magnitude within (1 +/- leakage)*|A|.
        # A ratio can combine the two worst cases, not cancel them.
        power_bound = 4 * leakage / (1 - leakage) ** 2

    if incident < max(floor, relative * peak):
        return unusable()
    ratio = complex(observed.forward[oi] / reference.forward[ri])
    return CalibratedModalTransfer(
        True, ratio, abs(ratio) ** 2, leakage, power_bound, measurement
    )


class GuidedMonitor:
    """Record contiguous full Yee steps and collocated tangential y profiles."""

    def __init__(self, solver, basis, x_index):
        self.basis = basis
        self.grid = basis.grid
        self.x_index = _index(x_index, self.grid, "x_index")
        _check_stencil(solver, basis, self.x_index)
        self._steps = []
        self._e = []
        self._h = []

    def record(self, before, after):
        n = before.step_index
        if (
            not isinstance(n, (int, np.integer))
            or isinstance(n, (bool, np.bool_))
            or n < 0
            or after.step_index != n + 1
            or (self._steps and n != self._steps[-1] + 1)
        ):
            raise ValueError("monitor needs contiguous complete Yee steps")
        e, h, sign = (
            ("Ez", "Hy", -1) if self.basis.polarization == "TM_z" else ("Ey", "Hz", 1)
        )
        i = self.x_index

        def row(state, k, j):
            a = np.asarray(state.fields[k])
            if (
                a.shape != self.grid.shape(k)
                or np.iscomplexobj(a)
                or not np.isfinite(a[j]).all()
            ):
                raise ValueError("invalid monitor field")
            return a[j]

        ep = np.array(row(before, e, i), copy=True)
        hp = (
            sign * 0.25 * sum(row(s, h, j) for s in (before, after) for j in (i - 1, i))
        )
        self._steps.append(int(n))
        self._e.append(ep)
        self._h.append(hp)

    @property
    def times_s(self):
        """Actual contiguous integer-step times (seconds)."""
        return np.asarray(self._steps, dtype=float) * self.grid.dt

    @property
    def instantaneous_power_w_m(self):
        """Raw signed colocated Poynting flux, independent of modal overlap."""
        if not self._steps:
            return np.empty(0)
        return self.grid.dy * np.sum(np.asarray(self._e) * np.asarray(self._h), axis=1)

    def spectrum(self, basis=None):
        """Raw rectangular-window Fourier coefficients, with local x phase.

        Window provenance enables CW qualification by calibrated_modal_transfer.
        The raw spectrum itself does not assert stationary CW or pulse completion.
        """
        basis = self.basis if basis is None else basis
        if (
            basis.grid != self.grid
            or basis.polarization != self.basis.polarization
            or not np.array_equal(basis.epsilon_r, self.basis.epsilon_r)
        ):
            raise ValueError("monitor basis material/grid mismatch")
        if len(self._steps) < 2:
            raise ValueError("at least two contiguous samples required")
        t = np.asarray(self._steps) * self.grid.dt
        w = 2 / len(t) * np.exp(2j * math.pi * basis.frequency_hz * t)
        return replace(
            decompose_guided(basis, w @ np.asarray(self._e), w @ np.asarray(self._h)),
            window=GuidedObservationWindow(self._steps[0], len(t), self.grid.dt),
            reference_x_m=self.x_index * self.grid.dx,
        )


class GuidedPMLDrive:
    """Opt-in aperture for a guided source in a matched PML domain.

    PML rejects corrections in damping cells. For a y absorber, a guided
    transverse profile may have tiny but nonzero tails there. Measure the
    relative L2 norm removed from *each tone's actual correction profile*
    before any step; reject if above the stated conservative budget. Never
    turn off the PML guard or call the aperture an exact source. Matched
    undisturbed guide reference runs remain required for normalization.
    """

    def __init__(self, source: GuidedSource, pml, *, max_discarded_fraction=1e-6):
        from .fdtd.pml import PML2D

        if not isinstance(pml, PML2D) or pml.solver is not source.solver:
            raise ValueError("guided source and PML solver mismatch")
        limit = _positive(max_discarded_fraction, "max_discarded_fraction")
        if limit > 1e-6:
            raise ValueError(
                "guide aperture may discard at most 1e-6 relative L2 per tone"
            )
        e, h = ("Ez", "Hy") if source.polarization == "TM_z" else ("Ey", "Hz")
        self._masks = {e: pml.active_mask(e), h: pml.active_mask(h)}
        planes = [source.start] if source.stop is None else [source.start, source.stop]
        worst = 0.0
        for i in planes:
            me, mh = self._masks[e][i], self._masks[h][i - 1]
            if np.all(me) or np.all(mh):
                raise ValueError("guided source plane intersects x PML")
            for mode in source.modes:
                # de is proportional to tangential H / local electric eps;
                # dh is proportional to tangential E. The factors dt/dx and
                # MU0 cancel in these per-profile relative norms.
                for profile, mask in (
                    (mode.fields[h] / source.solver.epsilon_r[e][i], me),
                    (mode.fields[e], mh),
                ):
                    norm = np.linalg.norm(profile)
                    discarded = float(np.linalg.norm(profile[mask]) / norm)
                    worst = max(worst, discarded)
        if not math.isfinite(worst) or worst > limit:
            raise ValueError(
                "guide mode tails exceed permitted aperture truncation; increase cladding"
            )
        self.source = source
        self.pml = pml
        self.max_discarded_fraction = worst

    def step(self, state):
        dh, de = self.source.corrections(state)
        for k, a in tuple(dh.items()) + tuple(de.items()):
            a[self._masks[k]] = 0.0
        return self.pml.step(state, magnetic_correction=dh, electric_correction=de)
