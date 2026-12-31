"""Calibrated homogeneous dielectric modes and x-normal total-field/scattered-field sources.

The incident convention is real[A exp(i(kx*(x-x0)+ky*y-omega*t))].
E is evaluated at n*dt and H at (n-1/2)*dt. Each TFSF plane corrects
only the two stencils straddling it, not any bulk residual. No production
kernel derivative is used to construct the incident wave.

A periodic transverse grid requires ky=2*pi*m/Ly. The discrete positive
kx branch is selected from the Yee dispersion relation. The electric
amplitude denotes the magnitude, not just a tangential component.
Fixed ky in a pulse means frequency-dependent incidence angle.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from footonics.fdtd import C0, EPSILON0, MU0, Grid2D, Yee2D

Z0 = MU0 * C0
_OFFSETS = {
    "Ez": (0.0, 0.0), "Hx": (0.0, 0.5), "Hy": (0.5, 0.0),
    "Ex": (0.5, 0.0), "Ey": (0.0, 0.5), "Hz": (0.5, 0.5),
}


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _positive(value, name):
    value = _finite(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _transverse(grid, transverse_k):
    ky = _finite(transverse_k, "transverse_k")
    if grid.boundary != "periodic":
        raise ValueError("calibrated sources and plane monitors require periodic y")
    mode = ky * grid.ny * grid.dy / (2 * math.pi)
    if not math.isfinite(mode) or abs(mode - round(mode)) > 1e-10:
        raise ValueError("transverse_k must be a periodic transverse Fourier mode")
    if abs(ky * grid.dy) >= math.pi:
        raise ValueError("transverse_k must lie strictly within the spatial Nyquist band")
    return ky


@dataclass(frozen=True)
class PlaneWaveMode:
    """Positive-x propagating discrete homogeneous mode (all wave numbers rad/m)."""

    frequency_hz: float
    kx: float
    ky: float
    kx_eff: float
    ky_eff: float
    omega_eff: float


def _permittivity(epsilon_r):
    epsilon = _finite(epsilon_r, "epsilon_r")
    if epsilon < 1:
        raise ValueError("epsilon_r must be >= 1")
    return epsilon


def plane_wave_mode(grid: Grid2D, frequency_hz: float, transverse_k=0.0,
                    epsilon_r=1.0) -> PlaneWaveMode:
    """Resolve a numerically distinct propagating Yee mode.

    Reject evanescent/aliased tones and unresolved proximity to grazing
    or axial spatial Nyquist, where the direction or port admittance
    cannot be qualified from a rounded dispersion argument.
    """
    epsilon = _permittivity(epsilon_r)
    velocity = C0 / math.sqrt(epsilon)
    frequency = _positive(frequency_hz, "frequency_hz")
    ky = _transverse(grid, transverse_k)
    omega = 2 * math.pi * frequency
    if not math.isfinite(omega) or omega * grid.dt >= math.pi:
        raise ValueError("frequency must lie strictly within the temporal Nyquist band")
    distance = velocity * grid.dt
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError("nonfinite or zero Yee propagation distance")
    sine = math.sin(omega * grid.dt / 2)
    s = sine / distance
    sy = math.sin(ky * grid.dy / 2) / grid.dy
    # Form the two dimensionless squared terms before subtraction. Close
    # to grazing their cancellation can leave an uncertain sign; close to
    # axial spatial Nyquist the rounded difference can also fall on the
    # wrong side of unity. Scale the existing 64-epsilon roundoff guard by
    # the terms, not by their potentially tiny difference. This is a
    # numerical qualification guard, not a physical cutoff shift.
    sx_dx = s * grid.dx
    sy_dx = sy * grid.dx
    x_sq, y_sq = sx_dx * sx_dx, sy_dx * sy_dx
    argument_sq = x_sq - y_sq
    margin = 64 * np.finfo(float).eps * max(1.0, x_sq, y_sq)
    if (
        not all(math.isfinite(a) for a in (x_sq, y_sq, argument_sq, margin))
        or not margin < argument_sq < 1 - margin
    ):
        raise ValueError(
            "frequency/transverse_k does not resolve a positive-x propagating Yee mode "
            "(evanescent, aliased or numerically unresolved cutoff)"
        )
    root = math.sqrt(argument_sq)
    kx = 2 * math.asin(root) / grid.dx
    kx_eff = 2 * root / grid.dx
    ky_eff = 2 * sy
    omega_eff = 2 * sine / grid.dt
    if not all(math.isfinite(a) for a in (kx, kx_eff, ky_eff, omega_eff)):
        raise ValueError("nonfinite Yee propagation constants")
    return PlaneWaveMode(frequency, kx, ky, kx_eff, ky_eff, omega_eff)


def vacuum_mode(grid: Grid2D, frequency_hz: float, transverse_k=0.0) -> PlaneWaveMode:
    """Convenience for the vacuum special case."""
    return plane_wave_mode(grid, frequency_hz, transverse_k, 1.0)


def _homogeneous_stencil(solver, index, epsilon_r):
    # A source/monitor at a material discontinuity is not homogeneous.
    if any(np.any(a[index - 1:index + 1, :] != epsilon_r)
           for a in solver.epsilon_r.values()):
        raise ValueError("source/monitor stencils must match the homogeneous epsilon_r")


def _index(value, grid, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or not 1 <= value <= grid.nx - 2):
        raise ValueError(f"{name} must be an interior x index (1..nx-2)")
    return int(value)


class DirectionalSource:
    """Exact discrete incident field driving one or two x-normal TFSF planes.

    The left plane at x=start*dx injects towards +x. An optional right
    plane at stop*dx subtracts the same incident field outside the slab.
    Without stop, only the internal left plane is corrected; the periodic
    x seam is not a source, so use a sufficiently long reference domain,
    a finite-time run, or a separately validated absorbing boundary.
    """

    def __init__(self, solver: Yee2D, *, start, stop, frequencies_hz, amplitudes, transverse_k, epsilon_r=1.0):
        if not isinstance(solver, Yee2D):
            raise TypeError("solver must be Yee2D")
        self.solver = solver
        self.grid = solver.grid
        self.polarization = solver.polarization
        self.transverse_k = _transverse(self.grid, transverse_k)
        self.epsilon_r = _permittivity(epsilon_r)
        self.start = _index(start, self.grid, "start")
        self.stop = None if stop is None else _index(stop, self.grid, "stop")
        if self.stop is not None and self.stop < self.start + 2:
            raise ValueError("stop must be at least two cells beyond start")
        _homogeneous_stencil(solver, self.start, self.epsilon_r)
        if self.stop is not None:
            _homogeneous_stencil(solver, self.stop, self.epsilon_r)
        self.modes = tuple(plane_wave_mode(self.grid, f, self.transverse_k, self.epsilon_r)
                           for f in frequencies_hz)
        self._amplitudes = np.array(amplitudes, dtype=np.complex128, copy=True)
        if (not self.modes or self._amplitudes.shape != (len(self.modes),)
                or not np.all(np.isfinite(self._amplitudes))):
            raise ValueError("one finite complex amplitude is required per frequency")
        self._amplitudes.setflags(write=False)
        self._omega = 2 * math.pi * np.array([m.frequency_hz for m in self.modes])
        self._kx = np.array([m.kx for m in self.modes])
        qx = np.array([m.kx_eff / m.omega_eff for m in self.modes])
        qy = np.array([m.ky_eff / m.omega_eff for m in self.modes])
        if self.polarization == "TM_z":
            self._coefficients = {"Ez": np.ones(len(self.modes)),
                                  "Hx": qy / MU0, "Hy": -qx / MU0}
        else:
            impedance = Z0 / math.sqrt(self.epsilon_r)
            epsilon = EPSILON0 * self.epsilon_r
            self._coefficients = {"Hz": np.full(len(self.modes), 1 / impedance),
                                  "Ex": -qy / (epsilon * impedance),
                                  "Ey": qx / (epsilon * impedance)}

    @classmethod
    def harmonic(cls, solver, *, frequency_hz, start, stop=None,
                 transverse_k=0.0, amplitude_v_m=1.0, phase_rad=0.0, epsilon_r=1.0):
        """A monochromatic wave with electric peak magnitude in V/m."""
        amplitude = _positive(amplitude_v_m, "amplitude_v_m")
        phase = _finite(phase_rad, "phase_rad")
        return cls(solver, start=start, stop=stop, frequencies_hz=[frequency_hz],
                   amplitudes=[amplitude * np.exp(1j * phase)], transverse_k=transverse_k,
                   epsilon_r=epsilon_r)

    @classmethod
    def pulse(cls, solver, *, center_frequency_hz, sigma_frequency_hz, delay_s,
              start, stop=None, transverse_k=0.0, amplitude_v_m=1.0, tones=61, epsilon_r=1.0):
        """Gaussian spectral packet spanning +/-6 sigma, normalized at x=start.

        The positive-frequency phasors peak coherently at y=0,t=delay_s
        (electric reference magnitude amplitude_v_m). A finite equally
        spaced spectrum recurs after the inverse frequency spacing. Choose
        delay, record length and domain to exclude tails and recurrences.
        """
        center = _positive(center_frequency_hz, "center_frequency_hz")
        sigma = _positive(sigma_frequency_hz, "sigma_frequency_hz")
        delay = _positive(delay_s, "delay_s")
        amplitude = _positive(amplitude_v_m, "amplitude_v_m")
        if (isinstance(tones, (bool, np.bool_)) or not isinstance(tones, Integral)
                or tones < 3 or tones % 2 != 1):
            raise ValueError("tones must be an odd integer >= 3")
        offsets = np.linspace(-6.0, 6.0, int(tones))
        frequencies = center + sigma * offsets
        if not np.all(np.isfinite(frequencies)) or frequencies[0] <= 0:
            raise ValueError("entire pulse band must have positive finite frequencies")
        weights = np.exp(-0.5 * offsets**2)
        weights *= amplitude / weights.sum()
        amplitudes = weights * np.exp(2j * math.pi * frequencies * delay)
        return cls(solver, start=start, stop=stop, frequencies_hz=frequencies,
                   amplitudes=amplitudes, transverse_k=transverse_k, epsilon_r=epsilon_r)

    @property
    def frequencies_hz(self):
        """Resolved positive spectral tones, in Hz."""
        return tuple(m.frequency_hz for m in self.modes)

    def _fields_at(self, component, x_indices, time_s):
        """Real incident component sampled at its staggered positions."""
        ox, oy = _OFFSETS[component]
        x = (np.asarray(x_indices) + ox - self.start) * self.grid.dx
        y = (np.arange(self.grid.ny) + oy) * self.grid.dy
        phase = self._kx[:, None] * x[None, :] - self._omega[:, None] * time_s
        spectra = self._amplitudes * self._coefficients[component]
        x_phasor = np.sum(spectra[:, None] * np.exp(1j * phase), axis=0)
        return np.real(x_phasor[:, None] * np.exp(1j * self.transverse_k * y[None, :]))

    def initial_state(self):
        """Exact masked incident initial state for a two-plane homogeneous reference.

        This initializes a steady-state reference, not a turn-on transient.
        For a real source launch use the solver's zero state and a delayed
        pulse with independently verified negligible initial packet tails.
        """
        if self.stop is None:
            raise ValueError("masked steady-state initialization requires a closed TFSF slab")
        if any(np.any(a != self.epsilon_r) for a in self.solver.epsilon_r.values()):
            raise ValueError("exact incident initialization requires the declared homogeneous domain")
        x = np.arange(self.grid.nx)
        mask = (x >= self.start) & (x < self.stop)
        fields = {}
        for name in self.solver.components:
            t = -self.grid.dt / 2 if name.startswith("H") else 0.0
            fields[name] = self._fields_at(name, x, t) * mask[:, None]
        return self.solver.initial_state(**fields)

    def corrections(self, state: YeeState):
        """Return additive (magnetic, electric) field increments for step n.

        For an increasing mask at i=start, both commutators receive sign
        -1; at a decreasing mask (stop), +1. The magnetic update at i-1
        uses tangential E_i at n, then the electric update at i uses the
        incident tangential H_(i-1) at n+1/2. No y derivatives cross the
        mask. Signs for TE are reversed by the Maxwell curl convention.
        """
        step_index = getattr(state, "step_index", None)
        if (isinstance(step_index, (bool, np.bool_))
                or not isinstance(step_index, Integral) or step_index < 0):
            raise ValueError("state must have a nonnegative integer step_index")
        t = step_index * self.grid.dt
        if self.polarization == "TM_z":
            electric, magnetic, curl_sign = "Ez", "Hy", 1
        else:
            electric, magnetic, curl_sign = "Ey", "Hz", -1
        dh = np.zeros(self.grid.shape(magnetic), dtype=np.float64)
        de = np.zeros(self.grid.shape(electric), dtype=np.float64)
        interfaces = [(self.start, -1)]
        if self.stop is not None:
            interfaces.append((self.stop, 1))
        for i, mask_sign in interfaces:
            electric_inc = self._fields_at(electric, [i], t)[0]
            magnetic_inc = self._fields_at(magnetic, [i - 1], t + self.grid.dt / 2)[0]
            dh[i - 1] = mask_sign * curl_sign * self.grid.dt / (MU0 * self.grid.dx) * electric_inc
            de[i] = mask_sign * curl_sign * self.grid.dt / (EPSILON0 * self.epsilon_r * self.grid.dx) * magnetic_inc
        return {magnetic: dh}, {electric: de}

    def step(self, solver: Yee2D, state: YeeState):
        """Advance the bound reference solver through both source corrections."""
        if solver is not self.solver:
            raise ValueError("source is calibrated against a different solver")
        dh, de = self.corrections(state)
        return solver.step(state, magnetic_correction=dh, electric_correction=de)

    def resolved_config(self):
        """Serializable incident-source parameters, including resolved modes."""
        return {
            "start": self.start, "stop": self.stop, "polarization": self.polarization,
            "transverse_k_rad_m": self.transverse_k, "epsilon_r": self.epsilon_r,
            "tones": [
                {"frequency_hz": mode.frequency_hz, "kx_rad_m": mode.kx,
                 "amplitude_real_v_m": float(a.real), "amplitude_imag_v_m": float(a.imag)}
                for mode, a in zip(self.modes, self._amplitudes)
            ],
        }
