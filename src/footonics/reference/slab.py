"""Continuum three-layer dielectric slab modes, independent of Yee matrices.

A core of width d at 0<=y<=d has index nc; semi-infinite left/right
claddings have nl,nr<nc. Uniform along x, invariant in z, lossless,
isotropic, nonmagnetic. Phasors exp(i beta x-i omega t). For Ez (TM_z)
continuity of F and F' applies; for Hz (TE_z) continuity of F and F'/eps.
Matching decaying half-space solutions gives
    h*d = order*pi + atan2(s_l,h) + atan2(s_r,h),
where h²=k0² nc²-beta², alpha_j²=beta²-k0² n_j² and
s_j=alpha_j (Ez) or (nc/nj)^2 alpha_j (Hz).
No production discretization, eigensolver, or material samples are used.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

C0 = 299_792_458.0
MU0 = 1.25663706212e-6
EPS0 = 1.0/(MU0*C0*C0)


def _positive(v, name):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real):
        raise ValueError(f"{name} must be real, finite and positive")
    v = float(v)
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be real, finite and positive")
    return v


@dataclass(frozen=True)
class SlabMode:
    order: int
    polarization: str
    frequency_hz: float
    width_m: float
    indices: tuple[float, float, float]
    effective_index: float
    beta_rad_m: float
    h_rad_m: float
    decay_left_rad_m: float
    decay_right_rad_m: float
    phase_left_rad: float
    amplitude: float
    parity: str | None

    def profile(self, y_m) -> np.ndarray:
        """Scalar Ez [V/m] or Hz [A/m], unit forward power on whole line."""
        y = np.asarray(y_m, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("sample positions must be finite")
        out = np.empty_like(y)
        left = y < 0
        right = y > self.width_m
        core = ~(left | right)
        out[left] = math.cos(self.phase_left_rad)*np.exp(self.decay_left_rad_m*y[left])
        out[right] = math.cos(self.h_rad_m*self.width_m-self.phase_left_rad)*np.exp(
            -self.decay_right_rad_m*(y[right]-self.width_m))
        out[core] = np.cos(self.h_rad_m*y[core]-self.phase_left_rad)
        return self.amplitude*out


def slab_modes(n_left: float, n_core: float, n_right: float, width_m: float,
               frequency_hz: float, polarization: str) -> tuple[SlabMode, ...]:
    """Return all strictly bound continuum modes, ordered by descending beta.

    Root finding is bisection of the interface-phase equation in n_eff, using
    monotonicity and explicit cutoff exclusion. No root at either light line
    or non-normalizable threshold is reported. Use SI throughout.
    """
    nl = _positive(n_left, "n_left")
    nc = _positive(n_core, "n_core")
    nr = _positive(n_right, "n_right")
    d = _positive(width_m, "width_m")
    f = _positive(frequency_hz, "frequency_hz")
    if min(nl,nr) < 1 or nc <= max(nl,nr) or not math.isfinite(nc*nc):
        raise ValueError("require finite indices 1<=nl,nr<nc")
    if polarization not in ("TM_z","TE_z"):
        raise ValueError("polarization must be TM_z or TE_z")
    omega = 2*math.pi*f
    k0 = omega/C0
    high, low = nc, max(nl,nr)
    if not math.isfinite(k0*nc*d) or k0*d == 0:
        raise ValueError("parameters exceed finite continuum range")
    rl, rr = ((1.0,1.0) if polarization=="TM_z" else ((nc/nl)**2,(nc/nr)**2))

    def terms(n):
        h = k0*math.sqrt(max(0.0,(nc-n)*(nc+n)))
        al = k0*math.sqrt(max(0.0,(n-nl)*(n+nl)))
        ar = k0*math.sqrt(max(0.0,(n-nr)*(n+nr)))
        pl = math.atan2(rl*al,h)
        pr = math.atan2(rr*ar,h)
        return h,al,ar,pl,pr

    def phase(n):
        h,_,_,pl,pr = terms(n)
        return h*d-pl-pr

    top = phase(low)
    if top > 10_000*math.pi:
        raise ValueError("continuum reference limited to 10,000 modes")
    modes = []
    # Strict cutoff; discard roots indistinguishable from an endpoint at
    # machine precision, not as physical absent modes but outside resolution.
    tolerance = 32*np.finfo(float).eps*max(1.0,abs(top))
    order=0
    while order*math.pi < top-tolerance:
        target = order*math.pi
        a,b = low,high
        for _ in range(100):
            mid = a+(b-a)/2
            if mid == a or mid == b:
                break
            if phase(mid)>target:
                a=mid
            else:
                b=mid
        n=(a+b)/2
        if not low < n < high:
            raise ValueError("continuum root too near light line to resolve")
        h,al,ar,pl,_=terms(n)
        beta=k0*n
        # Integrals of cos² within the slab, exponential tails on full half
        # lines. This exact continuum power integral is independent of any
        # sampled numerical grid. sinc evaluates the small-h*d limit.
        core=d/2*(1+math.cos(h*d-2*pl)*float(np.sinc(h*d/math.pi)))
        left=math.cos(pl)**2/(2*al)
        right=math.cos(h*d-pl)**2/(2*ar)
        if polarization=="TM_z":
            p=beta/(2*omega*MU0)*(left+core+right)
        else:
            p=beta/(2*omega*EPS0)*(left/nl**2+core/nc**2+right/nr**2)
        if not math.isfinite(p) or p<=0:
            raise ValueError("continuum normalization failed")
        modes.append(SlabMode(order,polarization,f,d,(nl,nc,nr),n,beta,h,al,ar,pl,
                              1/math.sqrt(p),("even" if order%2==0 else "odd") if nl==nr else None))
        order+=1
    return tuple(modes)
