"""Independent continuum symmetric double-slab supermode splitting."""

import math
from numbers import Real

C0 = 299_792_458.0


def coupled_supermode_betas(n_clad, n_core, width_m, gap_m, frequency_hz, polarization):
    """Fundamental even and odd bound propagation constants (rad/m).

    Two identical slabs of width w separated by gap g, infinite cladding.
    Solve on half of the mirror-symmetric geometry: gap field is cosh or sinh,
    respectively. At core entry the logarithmic derivative is alpha*tanh
    or alpha*coth(alpha*g/2), multiplied by eps_core/eps_clad for Hz.
    At the outer interface it is -alpha with the same material factor.
    Match the core sine/cosine phase; bisection uses no production matrix.
    """
    vals = (n_clad, n_core, width_m, gap_m, frequency_hz)
    if any(
        isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or x <= 0
        for x in vals
    ):
        raise ValueError("finite positive scalar inputs required")
    if not 1 <= n_clad < n_core or polarization not in ("TM_z", "TE_z"):
        raise ValueError("require core guiding index and supported polarization")
    k0 = 2 * math.pi * frequency_hz / C0
    r = 1.0 if polarization == "TM_z" else (n_core / n_clad) ** 2
    result = []
    for odd in (False, True):

        def mismatch(n):
            a = k0 * math.sqrt(max(0.0, (n - n_clad) * (n + n_clad)))
            h = k0 * math.sqrt(max(0.0, (n_core - n) * (n_core + n)))
            t = math.tanh(a * gap_m / 2)
            s = (2 / gap_m if a == 0 else a / t) if odd else a * t
            return h * width_m - math.atan2(r * s, h) - math.atan2(r * a, h)

        lo, hi = n_clad, n_core
        if mismatch(lo) <= 0:
            raise ValueError("both fundamental supermodes must be bound")
        for _ in range(100):
            m = (lo + hi) / 2
            if m == lo or m == hi:
                break
            if mismatch(m) > 0:
                lo = m
            else:
                hi = m
        result.append(k0 * (lo + hi) / 2)
    if not result[0] > result[1] > k0 * n_clad:
        raise ValueError("supermode splitting not numerically resolved")
    return tuple(result)
