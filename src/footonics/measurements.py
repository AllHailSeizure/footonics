"""x-normal homogeneous plane monitors with stagger-aware modal power.

For TM use E_t=Ez and H_t=-Hy; for TE use E_t=Ey and H_t=Hz, so
the instantaneous +x Poynting component is E_t*H_t in either mode.
E lies at integer x, H at half x. H is averaged across the two
neighboring x samples and across H^(n-1/2), H^(n+1/2), colocating at
x_i and t_n. Tangential y positions already agree (TM integer, TE half).

The rectangular-window Fourier convention for E(t,y) is
(2/N/ny) sum E(t,y) exp(+i omega t - i ky y). This estimates peak
phasors for a coherent real tone; for a complete pulse record it gives
window-normalized spectral coefficients, not a spectral density. Use
identical windows for comparisons and a usable-band/incident floor.

For a single propagating discrete homogeneous mode, the averaged H/E
admittance is Y*cos(kx dx/2)*cos(omega dt/2). Divide by that known
factor for directional separation, keeping the raw co-located flux
distinct. This is not a generic multi-mode or evanescent decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from footonics.fdtd import EPSILON0, MU0, Yee2D
from footonics.sources import (_finite, _homogeneous_stencil, _index, _permittivity, _positive,
                               _transverse, plane_wave_mode)


@dataclass(frozen=True)
class RawPlaneSpectrum:
    """Collocated tangential phasors, retaining the local x phase.

    Valid as a sampled-field diagnostic even for evanescent fields, without
    assigning traveling-mode admittance or incident/reflected power.
    """

    frequencies_hz: np.ndarray
    tangential_e_v_m: np.ndarray
    tangential_h_a_m: np.ndarray
    collocated_power_w_m: np.ndarray


@dataclass(frozen=True)
class PlaneSpectrum:
    """Modal power (W/m of invariant z), phasors (V/m), and validity mask.

    Incident means +x and reflected means -x, measured as nonnegative
    powers; net is incident minus reflected. Below the declared incident
    floor, reflected_fraction is NaN rather than a misleading ratio.
    """

    frequencies_hz: np.ndarray
    kx_rad_m: np.ndarray
    forward_e_v_m: np.ndarray
    backward_e_v_m: np.ndarray
    incident_power_w_m: np.ndarray
    reflected_power_w_m: np.ndarray
    net_power_w_m: np.ndarray
    collocated_power_w_m: np.ndarray
    usable: np.ndarray
    reflected_fraction: np.ndarray


class PlaneMonitor:
    """Record a homogeneous plane away from source/material/absorbing stencils."""

    def __init__(self, solver: Yee2D, x_index: int, *, epsilon_r=1.0):
        if not isinstance(solver, Yee2D):
            raise TypeError("solver must be Yee2D")
        self.grid = solver.grid
        self.polarization = solver.polarization
        _transverse(self.grid, 0)
        self.x_index = _index(x_index, self.grid, "x_index")
        self.epsilon_r = _permittivity(epsilon_r)
        _homogeneous_stencil(solver, self.x_index, self.epsilon_r)
        self.plane_x_m = self.x_index * self.grid.dx
        self._steps = []
        self._electric = []
        self._magnetic = []

    def _row(self, state, name, index):
        value = np.asarray(state.fields[name])
        if (value.shape != self.grid.shape(name) or np.iscomplexobj(value)
                or not np.issubdtype(value.dtype, np.number)):
            raise ValueError(f"invalid {name} field at monitor")
        row = np.array(value[index], dtype=np.float64, copy=True)
        if not np.all(np.isfinite(row)):
            raise ValueError(f"nonfinite {name} at monitor")
        return row

    def record(self, before, after):
        """Record E_n with both neighboring H half steps from a full update.

        The before and after objects may be either YeeState or compatible
        field/step_index states from other steppers. A contiguous time
        record is required; no implicit interpolation of missing samples.
        """
        n = getattr(before, "step_index", None)
        nxt = getattr(after, "step_index", None)
        if (isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 0
                or isinstance(nxt, (bool, np.bool_)) or not isinstance(nxt, Integral)
                or nxt != n + 1 or (self._steps and n != self._steps[-1] + 1)):
            raise ValueError("monitor requires contiguous adjacent Yee steps")
        i = self.x_index
        if self.polarization == "TM_z":
            e_name, h_name, sign = "Ez", "Hy", -1
        else:
            e_name, h_name, sign = "Ey", "Hz", 1
        e = self._row(before, e_name, i)
        h = sign * 0.25 * sum(
            self._row(state, h_name, j)
            for state in (before, after) for j in (i - 1, i)
        )
        self._steps.append(int(n))
        self._electric.append(e)
        self._magnetic.append(h)

    @property
    def times_s(self):
        return np.array(self._steps, dtype=np.float64) * self.grid.dt

    @property
    def instantaneous_power_w_m(self):
        """Signed raw colocated Poynting flux integrated over one y period."""
        if not self._steps:
            return np.empty(0, dtype=np.float64)
        return self.grid.dy * np.sum(np.asarray(self._electric) * np.asarray(self._magnetic), axis=1)

    def raw_spectrum(self, frequencies_hz, *, transverse_k=0.0):
        """Return raw collocated phasors, including evanescent fields.

        Removes only the declared temporal and transverse phase; local
        x phase is retained and no propagating-mode power is inferred.
        """
        if len(self._steps) < 2:
            raise ValueError("at least two monitor samples are required")
        ky = _transverse(self.grid, transverse_k)
        frequencies = np.array([_positive(f, "frequency_hz") for f in frequencies_hz])
        if (not len(frequencies) or np.any(np.diff(frequencies) <= 0)
                or np.any(frequencies * self.grid.dt >= 0.5)):
            raise ValueError("frequencies must be strictly increasing below temporal Nyquist")
        y_offset = 0.0 if self.polarization == "TM_z" else 0.5
        y = (np.arange(self.grid.ny) + y_offset) * self.grid.dy
        space = np.exp(-1j * ky * y) / self.grid.ny
        time = (2 / len(self._steps)) * np.exp(
            2j * math.pi * frequencies[:, None] * self.times_s[None, :]
        )
        e = time @ (np.asarray(self._electric) @ space)
        h = time @ (np.asarray(self._magnetic) @ space)
        raw = 0.5 * self.grid.ny * self.grid.dy * np.real(e * np.conjugate(h))
        if not all(np.all(np.isfinite(a)) for a in (e, h, raw)):
            raise FloatingPointError("nonfinite plane spectral measurement")
        return RawPlaneSpectrum(frequencies, e, h, raw)

    def spectrum(self, frequencies_hz, *, transverse_k=0.0,
                 incident_floor=1e-18, relative_floor=1e-6):
        """Resolve a directional homogeneous spectrum using the declared ky and band.

        incident_floor is absolute calibrated modal power in W/m.
        relative_floor is a fraction of the maximum incident power *in
        this record*. For a scattering comparison select the usable band
        from the independent incident reference, not from the scattered
        measurement alone.
        """
        floor = _positive(incident_floor, "incident_floor")
        relative = _finite(relative_floor, "relative_floor")
        if not 0 <= relative <= 1:
            raise ValueError("relative_floor must lie within [0, 1]")
        ky = _transverse(self.grid, transverse_k)
        raw_spectrum = self.raw_spectrum(frequencies_hz, transverse_k=ky)
        frequencies = raw_spectrum.frequencies_hz
        modes = tuple(plane_wave_mode(self.grid, f, ky, self.epsilon_r) for f in frequencies)
        kx = np.array([m.kx for m in modes])
        omega_eff = np.array([m.omega_eff for m in modes])
        kx_eff = np.array([m.kx_eff for m in modes])
        e, h = raw_spectrum.tangential_e_v_m, raw_spectrum.tangential_h_a_m
        if self.polarization == "TM_z":
            admittance = kx_eff / (MU0 * omega_eff)
        else:
            admittance = EPSILON0 * self.epsilon_r * omega_eff / kx_eff
        collocation = (np.cos(kx * self.grid.dx / 2)
                       * np.cos(math.pi * frequencies * self.grid.dt))
        corrected_h = h / collocation
        forward = 0.5 * (e + corrected_h / admittance)
        backward = 0.5 * (e - corrected_h / admittance)
        scale = 0.5 * self.grid.ny * self.grid.dy
        incident = scale * admittance * np.abs(forward)**2
        reflected = scale * admittance * np.abs(backward)**2
        raw = raw_spectrum.collocated_power_w_m
        if not all(np.all(np.isfinite(a)) for a in (forward, backward, incident, reflected, raw)):
            raise FloatingPointError("nonfinite plane spectral measurement")
        usable = incident >= max(floor, relative * float(incident.max()))
        fraction = np.full(incident.shape, np.nan, dtype=np.float64)
        np.divide(reflected, incident, out=fraction, where=usable)
        return PlaneSpectrum(frequencies, kx, forward, backward, incident, reflected,
                             incident - reflected, raw, usable, fraction)
