"""Lossless, z-invariant isotropic dielectric Yee reference kernel.

Axis 0 is x, axis 1 is y. Grid dimensions count cells, not vertices.
Physical field locations (in units dx, dy) are:

    TM_z: Ez=(i,j), Hx=(i,j+1/2), Hy=(i+1/2,j)
    TE_z: Hz=(i+1/2,j+1/2), Ex=(i+1/2,j), Ey=(i,j+1/2)

Periodic arrays all have shape (nx,ny), with wraparound and no duplicated
endpoints. PEC arrays include boundary DOFs: Ez (nx+1,ny+1), Hx (nx+1,ny),
Hy (nx,ny+1), Hz (nx,ny), Ex (nx,ny+1), Ey (nx+1,ny).
PEC tangential E is exactly zero: all Ez perimeter nodes, Ex on y walls
and Ey on x walls. Nonzero initial normal B at PEC walls is held fixed.

A state at integer step n holds E(n*dt) and H((n-1/2)*dt). First update
H using Faraday's law; then E using Ampere's law. All E are V/m, H are
A/m; coordinates m, time s. Material epsilon_r is a scalar or explicit
sample arrays on each E component's own grid (no implicit interface
averaging). Permeability is mu0. No conductivity or dispersion. Optional field
increments enable separately implemented sources.

Discrete magnetic Gauss in TM is div(mu0*H) at cell centres, using
forward differences. Electric Gauss in TE is div(eps0*eps_r*E) at
vertices, using backward differences (PEC interior only, permitting
wall surface charge). Other divergence components vanish by z invariance.
The curl-div identities preserve the initial discrete constraints, not
necessarily zero if initial conditions violate them.

The exact stagger-aware source-free energy is 1/2 sum(eps*E_n^2 +
mu*H_(n-1/2)*H_(n+1/2))*dx*dy (J/m), with half dual-cell weights
at boundary DOFs. H_(n+1/2) is calculated without modifying the state.
This cross-time quadratic, not arbitrary simultaneous E/H squares,
is conserved by leapfrog summation by parts for periodic or PEC walls.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

C0 = 299_792_458.0
MU0 = 1.25663706212e-6
EPSILON0 = 1.0 / (MU0 * C0**2)

# Deliberately retain 10% headroom from the theoretical 2D CFL limit.
CFL_SAFETY_FACTOR = 0.9

_COMPONENTS = {"TM_z": ("Ez", "Hx", "Hy"), "TE_z": ("Ex", "Ey", "Hz")}
_ELECTRIC = {"TM_z": ("Ez",), "TE_z": ("Ex", "Ey")}
_MAGNETIC = {"TM_z": ("Hx", "Hy"), "TE_z": ("Hz",)}


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and positive")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


@dataclass(frozen=True)
class Grid2D:
    """Physical rectangular grid; nx/ny count cells, dt is seconds."""

    nx: int
    ny: int
    dx: float
    dy: float
    dt: float
    boundary: str = "periodic"

    def __post_init__(self):
        for name in ("nx", "ny"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
            object.__setattr__(self, name, int(value))
        for name in ("dx", "dy", "dt"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        for spacing in (self.dx, self.dy):
            if not math.isfinite(1.0 / spacing):
                raise ValueError("inverse grid spacing must be finite")
        if self.boundary not in ("periodic", "pec"):
            raise ValueError("boundary must be 'periodic' or 'pec'")

    def shape(self, component: str) -> tuple[int, int]:
        """Array shape of a Yee component, independent of its polarization."""
        if component not in ("Ez", "Hx", "Hy", "Ex", "Ey", "Hz"):
            raise ValueError(f"unknown Yee component: {component}")
        if self.boundary == "periodic":
            return self.nx, self.ny
        offsets = {"Ez": (1, 1), "Hx": (1, 0), "Hy": (0, 1),
                   "Ex": (0, 1), "Ey": (1, 0), "Hz": (0, 0)}
        x, y = offsets[component]
        return self.nx + x, self.ny + y


@dataclass(frozen=True)
class YeeState:
    """Fields at one integer step and preceding magnetic half step.

    Arrays may be inspected directly. Stepping validates inputs, returns
    fresh float64 arrays and never mutates the supplied state.
    """

    fields: Mapping[str, np.ndarray]
    step_index: int = 0


def _real_array(value, shape, component, *, allow_scalar=False):
    original = np.asarray(value)
    if (not np.issubdtype(original.dtype, np.number)
            or np.issubdtype(original.dtype, np.complexfloating)):
        raise ValueError(f"{component} must be real numeric data")
    if allow_scalar and original.ndim == 0:
        array = np.full(shape, float(original), dtype=np.float64)
    else:
        array = np.array(original, dtype=np.float64, copy=True)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{component} must have shape {shape} and finite values")
    return array


def _forward(a, axis, spacing):
    return (np.roll(a, -1, axis=axis) - a) / spacing


def _backward(a, axis, spacing):
    return (a - np.roll(a, 1, axis=axis)) / spacing


class Yee2D:
    """Deterministic NumPy reference backend with explicit physical inputs.

    The largest sampled wave speed c/sqrt(min epsilon_r) sets the CFL
    bound. dt must be <= 0.9 times that bound (strictly below instability).
    E-component materials are copied on construction and exposed read-only.
    """

    def __init__(self, grid: Grid2D, polarization: str, epsilon_r=1.0):
        if not isinstance(grid, Grid2D):
            raise TypeError("grid must be Grid2D")
        if polarization not in _COMPONENTS:
            raise ValueError("polarization must be 'TM_z' or 'TE_z'")
        self.grid = grid
        self.polarization = polarization
        self.components = _COMPONENTS[polarization]
        names = _ELECTRIC[polarization]
        if isinstance(epsilon_r, Mapping):
            if set(epsilon_r) != set(names):
                raise ValueError(f"epsilon_r mapping must contain exactly {names}")
            data = epsilon_r
        else:
            if np.asarray(epsilon_r).ndim != 0:
                raise ValueError("nonuniform epsilon_r requires an E-component mapping")
            data = {name: epsilon_r for name in names}
        self._epsilon_r = {}
        self._epsilon = {}
        for name in names:
            array = _real_array(data[name], grid.shape(name), name, allow_scalar=True)
            if np.any(array < 1):
                raise ValueError("epsilon_r must be >= 1")
            array.setflags(write=False)
            self._epsilon_r[name] = array
            self._epsilon[name] = EPSILON0 * array
        self.vmax = C0 / math.sqrt(min(np.min(a) for a in self._epsilon_r.values()))
        self.cfl_limit = (1.0 / math.hypot(1.0 / grid.dx, 1.0 / grid.dy)) / self.vmax
        if grid.dt >= self.cfl_limit or grid.dt > CFL_SAFETY_FACTOR * self.cfl_limit:
            raise ValueError(f"dt exceeds conservative CFL limit ({CFL_SAFETY_FACTOR * self.cfl_limit:g} s)")
        if (not math.isfinite(grid.dt / MU0)
                or any(not np.all(np.isfinite(grid.dt / a)) for a in self._epsilon.values())):
            raise ValueError("material update coefficients must be finite")

    @property
    def epsilon_r(self):
        """Independent copies of the permittivity samples (E-component keys)."""
        return {name: array.copy() for name, array in self._epsilon_r.items()}

    def _pec_check(self, fields):
        if self.grid.boundary != "pec":
            return
        if self.polarization == "TM_z":
            ez = fields["Ez"]
            walls = (ez[0, :], ez[-1, :], ez[:, 0], ez[:, -1])
        else:
            ex, ey = fields["Ex"], fields["Ey"]
            walls = (ex[:, 0], ex[:, -1], ey[0, :], ey[-1, :])
        if any(np.any(wall != 0) for wall in walls):
            raise ValueError("PEC tangential electric field must be zero on walls")

    def initial_state(self, **fields) -> YeeState:
        """Create a step-zero state; omitted components default to zero."""
        if set(fields) - set(self.components):
            raise ValueError(f"fields must be among {self.components}")
        arrays = {
            name: _real_array(fields[name], self.grid.shape(name), name)
            if name in fields else np.zeros(self.grid.shape(name), dtype=np.float64)
            for name in self.components
        }
        self._pec_check(arrays)
        return YeeState(arrays)

    def _validated(self, state):
        if not isinstance(state, YeeState):
            raise TypeError("state must be YeeState")
        if (isinstance(state.step_index, (bool, np.bool_))
                or not isinstance(state.step_index, Integral) or state.step_index < 0):
            raise ValueError("step_index must be a nonnegative integer")
        if set(state.fields) != set(self.components):
            raise ValueError(f"state fields must contain exactly {self.components}")
        arrays = {name: _real_array(state.fields[name], self.grid.shape(name), name)
                  for name in self.components}
        self._pec_check(arrays)
        return arrays

    def _advance_h(self, fields):
        g = self.grid
        factor = g.dt / MU0
        periodic = g.boundary == "periodic"
        if self.polarization == "TM_z":
            ez = fields["Ez"]
            dy = _forward(ez, 1, g.dy) if periodic else np.diff(ez, axis=1) / g.dy
            dx = _forward(ez, 0, g.dx) if periodic else np.diff(ez, axis=0) / g.dx
            return {"Hx": fields["Hx"] - factor * dy,
                    "Hy": fields["Hy"] + factor * dx}
        ex, ey = fields["Ex"], fields["Ey"]
        dx = _forward(ey, 0, g.dx) if periodic else np.diff(ey, axis=0) / g.dx
        dy = _forward(ex, 1, g.dy) if periodic else np.diff(ex, axis=1) / g.dy
        return {"Hz": fields["Hz"] + factor * (dy - dx)}

    def _corrections(self, corrections, names):
        if corrections is None:
            return {}
        if not isinstance(corrections, Mapping) or set(corrections) - set(names):
            raise ValueError(f"corrections must be a mapping with keys among {names}")
        return {
            name: _real_array(value, self.grid.shape(name), name)
            for name, value in corrections.items()
        }

    def step(
        self, state: YeeState, *, magnetic_correction=None, electric_correction=None,
    ) -> YeeState:
        """Advance H then E, with optional additive field increments.

        Magnetic increments (A/m) apply before the electric curl update;
        electric increments (V/m) apply after it. Omitting both is the
        original source-free update. Driven fields need not conserve the
        source-free energy or Gauss constraints.
        """
        f = self._validated(state)
        g = self.grid
        dh = self._corrections(magnetic_correction, _MAGNETIC[self.polarization])
        de = self._corrections(electric_correction, _ELECTRIC[self.polarization])
        h = self._advance_h(f)
        for name, increment in dh.items():
            h[name] += increment
        periodic = g.boundary == "periodic"
        if self.polarization == "TM_z":
            hx, hy = h["Hx"], h["Hy"]
            ez = f["Ez"]
            coeff = g.dt / self._epsilon["Ez"]
            if periodic:
                ez += coeff * (_backward(hy, 0, g.dx) - _backward(hx, 1, g.dy))
            else:
                ez[1:-1, 1:-1] += coeff[1:-1, 1:-1] * (
                    np.diff(hy, axis=0)[:, 1:-1] / g.dx
                    - np.diff(hx, axis=1)[1:-1, :] / g.dy)
        else:
            hz = h["Hz"]
            ex, ey = f["Ex"], f["Ey"]
            cx, cy = g.dt / self._epsilon["Ex"], g.dt / self._epsilon["Ey"]
            if periodic:
                ex += cx * _backward(hz, 1, g.dy)
                ey -= cy * _backward(hz, 0, g.dx)
            else:
                ex[:, 1:-1] += cx[:, 1:-1] * np.diff(hz, axis=1) / g.dy
                ey[1:-1, :] -= cy[1:-1, :] * np.diff(hz, axis=0) / g.dx
        for name, increment in de.items():
            f[name] += increment
        f.update(h)
        self._pec_check(f)
        if not all(np.all(np.isfinite(array)) for array in f.values()):
            raise FloatingPointError("nonfinite field after Yee update")
        return YeeState(f, int(state.step_index) + 1)

    def gauss_residual(self, state: YeeState) -> np.ndarray:
        """Nontrivial divergence: div(B) for TM, div(D) for TE."""
        f = self._validated(state)
        g = self.grid
        if self.polarization == "TM_z":
            bx, by = MU0 * f["Hx"], MU0 * f["Hy"]
            if g.boundary == "periodic":
                return _forward(bx, 0, g.dx) + _forward(by, 1, g.dy)
            return np.diff(bx, axis=0) / g.dx + np.diff(by, axis=1) / g.dy
        dx, dy = self._epsilon["Ex"] * f["Ex"], self._epsilon["Ey"] * f["Ey"]
        if g.boundary == "periodic":
            return _backward(dx, 0, g.dx) + _backward(dy, 1, g.dy)
        return (np.diff(dx, axis=0)[:, 1:-1] / g.dx
                + np.diff(dy, axis=1)[1:-1, :] / g.dy)

    def energy(self, state: YeeState) -> float:
        """Stagger-aware discrete source-free energy in J per metre of z."""
        f = self._validated(state)
        h = self._advance_h(f)
        total = 0.0
        for name in _ELECTRIC[self.polarization]:
            total += self._weighted_sum(name, self._epsilon[name] * f[name]**2)
        for name in _MAGNETIC[self.polarization]:
            total += self._weighted_sum(name, MU0 * f[name] * h[name])
        result = 0.5 * self.grid.dx * self.grid.dy * total
        if not math.isfinite(result):
            raise FloatingPointError("nonfinite discrete energy")
        return result

    def _weighted_sum(self, name, array):
        if self.grid.boundary == "pec":
            # Boundary dual cells have half width in each nodal direction.
            shape = self.grid.shape(name)
            if shape[0] == self.grid.nx + 1:
                array = array.copy()
                array[[0, -1], :] *= 0.5
            if shape[1] == self.grid.ny + 1:
                array = array.copy()
                array[:, [0, -1]] *= 0.5
        return float(np.sum(array))
