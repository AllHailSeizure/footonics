"""Reference 1D bound modes of a straight, z-invariant dielectric guide.

Real positive beta at prescribed angular frequency under exp(i beta x-i omega t).
The guide is uniform in x, with cell-centred relative permittivity in y.
The outer transverse walls use the same PEC conditions as the Yee kernel:
Ez vanishes at both outer vertices; dHz/dy vanishes at both walls. Bound
modes must decay well before those artificial boundaries. This is a
frequency-domain spatial discretization, not the fully discrete FDTD dispersion
relation (the calibrated FDTD port/source implementation is separate).

TM_z (Ez) is s/TE-to-x; TE_z (Hz) is p/TM-to-x. At x=0, component
coordinates follow the Yee y positions: Ez,Hy and Ex are at vertices,
Hx,Hz and Ey at cell centres (Ex only belongs to TE_z).
Fields are complex phasors in SI; power is time-averaged W per metre of z.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from .fdtd.yee import C0, EPSILON0, MU0


def _positive(value: float, name: str) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _profile(epsilon_r) -> np.ndarray:
    raw = np.asarray(epsilon_r)
    if raw.ndim != 1 or raw.size < 4 or raw.dtype.kind not in "fiu":
        raise ValueError("epsilon_r must be a real 1D cell profile with >= 4 cells")
    er = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(er).all() or np.any(er < 1.0):
        raise ValueError("epsilon_r must be finite and >= 1")
    return er


def _constants(frequency_hz, dy_m):
    f = _positive(frequency_hz, "frequency_hz")
    dy = _positive(dy_m, "dy_m")
    omega = 2.0 * math.pi * f
    q0 = omega / C0 * dy
    if not math.isfinite(omega) or not math.isfinite(q0*q0) or q0*q0 == 0:
        raise ValueError("frequency and spacing are outside finite numerical range")
    return f, dy, omega, q0


def _vertex_epsilon(er):
    return 0.5*er[:-1] + 0.5*er[1:]


def transverse_operators(epsilon_r, dy_m: float, frequency_hz: float,
                         polarization: str) -> tuple[np.ndarray, np.ndarray]:
    """Return real symmetric A and positive diagonal B for A u=q² B u.

    q=beta*dy is dimensionless. Ez unknowns are interior vertices with
    Dirichlet outer values; Hz unknowns are cell centres with zero normal flux
    at outer walls. For Hz, vertex inverse permittivity is the reciprocal of
    the arithmetic dual-volume permittivity, as in the planar Yee sampling.
    B is returned as a vector, not a dense matrix.
    """
    er = _profile(epsilon_r)
    _, _, _, q0 = _constants(frequency_hz, dy_m)
    if polarization == "TM_z":
        n = er.size - 1
        with np.errstate(over="ignore", invalid="ignore"):
            diag = q0*q0 * _vertex_epsilon(er) - 2.0
        links = np.ones(n - 1)
        b = np.ones(n)
    elif polarization == "TE_z":
        inv = 1.0 / _vertex_epsilon(er)
        # Finite-volume divergence of the face flux; no flux at PEC walls.
        diag = q0*q0 - np.r_[0.0, inv] - np.r_[inv, 0.0]
        links = inv
        b = 1.0 / er
    else:
        raise ValueError("polarization must be 'TM_z' or 'TE_z'")
    a = np.diag(diag) + np.diag(links, 1) + np.diag(links, -1)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b <= 0.0):
        raise ValueError("material and grid exceed finite operator range")
    return a, b


def _unresolved_identity_indices(sym, values, vectors, candidates):
    """Identify adjacent candidate eigenpairs with overlapping error intervals.

    The norm of the residual of a unit vector for a real symmetric matrix
    bounds its distance to the spectrum, not the accuracy of an individual
    eigenvector. Add a conservative 64-epsilon operator-scale allowance
    (as for the light-line gate) to cover roundoff in the transformed
    operator and residual calculation. This is a numerical qualification
    guard, not a theorem certifying separate eigenvector identities, and
    not a spatial discretization error bound.
    """
    indices = np.flatnonzero(candidates)
    if len(indices) < 2:
        return set()
    scale = 64 * np.finfo(float).eps * max(1.0, np.linalg.norm(sym, np.inf))
    vec = vectors[:, indices]
    lam = values[indices]
    radii = (
        np.linalg.norm(sym @ vec - vec * lam, axis=0)
        / np.linalg.norm(vec, axis=0)
        + scale
    )
    if not np.isfinite(radii).all():
        raise ValueError("nonfinite mode identity uncertainty")
    overlaps = np.diff(lam) <= radii[:-1] + radii[1:]
    unresolved = set()
    for left, right in zip(indices[:-1][overlaps], indices[1:][overlaps]):
        unresolved.update((int(left), int(right)))
    return unresolved


def _cladding_cells(er):
    left = next((i for i, v in enumerate(er) if v != er[0]), er.size)
    right = next((i for i, v in enumerate(er[::-1]) if v != er[-1]), er.size)
    return left, right


@dataclass(frozen=True)
class GuidedMode:
    """Positive-beta candidate; only qualification="guided" is usable."""

    polarization: str
    frequency_hz: float
    beta_rad_m: float
    effective_index: float
    relative_residual: float
    power_w_per_m: float
    core_power_fraction: float
    cladding_decay_lengths: tuple[float, float]
    parity: str | None
    qualification: str
    y_vertices_m: np.ndarray
    y_centres_m: np.ndarray
    fields: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class ModeSolution:
    """Candidates above both cladding light lines; only guided are usable."""

    guided: tuple[GuidedMode, ...]
    unresolved: tuple[GuidedMode, ...]


def _freeze(array):
    array.setflags(write=False)
    return array


def solve_modes(epsilon_r, dy_m: float, frequency_hz: float,
                polarization: str, *, min_cladding_decay: float = 5.0
                ) -> ModeSolution:
    """Dense NumPy reference solver (O(N^3)); no extra dependencies.

    Candidate eigenvalues must exceed both cladding light lines and remain
    below the maximum material light line. A mode is qualified only if each
    uniform edge cladding spans at least min_cladding_decay amplitude
    e-folding lengths, a conservative finite-box truncation heuristic.
    Near-cutoff candidates with inadequate cladding are returned separately;
    radiation-box eigenpairs are never returned as bound modes. Candidates
    with overlapping numerical eigenvalue uncertainty intervals have
    unresolved individual identity (not a claim of no physical bound mode).
    A unit-power mode has sqrt(W/m)-compatible excitation amplitude.
    """
    er = _profile(epsilon_r)
    f, dy, omega, q0 = _constants(frequency_hz, dy_m)
    min_decay = _positive(min_cladding_decay, "min_cladding_decay")
    if min_decay < 5.0:
        raise ValueError("min_cladding_decay must be at least 5 for qualification")
    a, b = transverse_operators(er, dy, f, polarization)
    scale = 1.0 / np.sqrt(b)
    with np.errstate(over="ignore", invalid="ignore"):
        sym = scale[:, None] * a * scale[None, :]
    if not np.isfinite(sym).all():
        raise ValueError("material and grid exceed finite eigenproblem range")
    # Roundoff in row/column scaling must not choose different triangles.
    sym = 0.5 * sym + 0.5 * sym.T
    lam, w = np.linalg.eigh(sym)
    if not np.isfinite(lam).all():
        raise ValueError("eigenproblem returned nonfinite eigenvalues")
    left, right = _cladding_cells(er)
    k0 = omega / C0
    lower = q0*q0 * max(er[0], er[-1])
    upper = q0*q0 * np.max(er)
    if not math.isfinite(upper):
        raise ValueError("material and grid exceed finite light-line range")
    if left == er.size:
        return ModeSolution((), ())
    # Roundoff-sized margin rejects numerical box eigenvalues at the light line.
    margin = 64*np.finfo(float).eps*max(1.0, abs(upper))
    candidates = (lower + margin < lam) & (lam <= upper + margin)
    unresolved_identity = _unresolved_identity_indices(sym, lam, w, candidates)
    yv = _freeze(np.arange(er.size+1, dtype=float)*dy)
    yc = _freeze((np.arange(er.size, dtype=float)+0.5)*dy)
    if not np.isfinite(yv).all():
        raise ValueError("nonfinite transverse coordinates")
    ev = _vertex_epsilon(er)
    gv, uv = [], []
    # Highest beta first; choose the phase by positive largest-magnitude value.
    for idx in range(lam.size-1, -1, -1):
        q2 = float(lam[idx])
        if not lower + margin < q2 <= upper + margin:
            continue
        raw = scale*w[:, idx]
        raw /= np.max(np.abs(raw))
        if raw[np.argmax(np.abs(raw))] < 0.0:
            raw = -raw
        au = a @ raw
        bu = q2*b*raw
        residual = float(np.linalg.norm(au-bu) /
                         max(np.linalg.norm(au)+np.linalg.norm(bu),
                             np.finfo(float).tiny))
        beta = math.sqrt(q2)/dy
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError("nonfinite propagation constant")
        # Uniform-cladding difference equation has exp(-gamma*j), with
        # 2*sinh(gamma/2) = sqrt(q²-q0²*epsilon). Use its actual discrete
        # decay, not the larger continuum exponent on coarse grids.
        decay = (2*left*math.asinh(0.5*math.sqrt(q2-q0*q0*er[0])),
                 2*right*math.asinh(0.5*math.sqrt(q2-q0*q0*er[-1])))
        if not math.isfinite(residual) or residual > 1e-10:
            qualification = "unresolved_residual"
        elif min(decay) < min_decay:
            qualification = "unresolved_cladding"
        elif idx in unresolved_identity:
            qualification = "unresolved_identity"
        else:
            qualification = "guided"
        # Integrate the physical phasor flux before normalizing. For Ez nodes
        # the outer PEC values are zero, hence the endpoint dual weights vanish.
        if polarization == "TM_z":
            ez = np.r_[0.0, raw, 0.0].astype(complex)
            hy = -beta/(omega*MU0)*ez
            hx = -1j*np.diff(ez)/(dy*omega*MU0)
            density = -0.5*np.real(ez*np.conj(hy))
            fields = {"Ez": ez, "Hx": hx, "Hy": hy}
            core_density = density[left+1:er.size-right]
        else:
            hz = raw.astype(complex)
            ey = beta/(omega*EPSILON0*er)*hz
            ex = np.r_[0.0, 1j*np.diff(hz)/(dy*omega*EPSILON0*ev), 0.0]
            density = 0.5*np.real(ey*np.conj(hz))
            fields = {"Hz": hz, "Ex": ex, "Ey": ey}
            core_density = density[left:er.size-right]
        # Report flux fraction in dual cells fully inside the non-edge region;
        # interface vertices can contribute to the denominator but not numerator.
        p = float(dy*np.sum(density))
        if not math.isfinite(p) or p <= 0 or not all(
                np.isfinite(v).all() for v in fields.values()):
            raise ValueError("mode has nonfinite or nonpositive forward power")
        core = float(dy*np.sum(core_density)/p)
        normalized = {k: _freeze(v/math.sqrt(p)) for k, v in fields.items()}
        if not all(np.isfinite(v).all() for v in normalized.values()):
            raise ValueError("power normalization exceeded finite range")
        if polarization == "TM_z":
            norm_power = -0.5*dy*np.real(np.vdot(normalized["Hy"], normalized["Ez"]))
        else:
            norm_power = 0.5*dy*np.real(np.vdot(normalized["Hz"], normalized["Ey"]))
        parity = None
        if np.array_equal(er, er[::-1]):
            norm = np.linalg.norm(raw)
            if np.linalg.norm(raw-raw[::-1]) <= 1e-7*norm:
                parity = "even"
            elif np.linalg.norm(raw+raw[::-1]) <= 1e-7*norm:
                parity = "odd"
        mode = GuidedMode(polarization, f, beta, beta/k0, residual,
                          float(norm_power), core, tuple(map(float, decay)),
                          parity, qualification, yv, yc,
                          MappingProxyType(normalized))
        (gv if qualification == "guided" else uv).append(mode)
    return ModeSolution(tuple(gv), tuple(uv))
