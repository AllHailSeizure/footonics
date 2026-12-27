"""Independent Fresnel and finite-slab coefficients.

Only lossless, nonmagnetic, isotropic media; SI frequency and thickness.
Angles are radians from the interface normal. Fields use exp(i k·x - i ωt).
Both s and p coefficients refer to the same tangential electric-field
coordinate on each side (not a reflected p-polarization basis that flips sign).
The transmitted coefficient of a slab is referenced to its exit plane.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

C0 = 299_792_458.0


@dataclass(frozen=True)
class PlanarCoefficients:
    reflection: complex
    transmission: complex
    reflectance: float
    transmittance: float


def _index(n: float) -> float:
    n = float(n)
    if not math.isfinite(n) or n < 1 or not math.isfinite(n * n):
        raise ValueError("refractive index and its square must be finite, with index at least one")
    return n


def _q(n: float, n_incident: float, q_incident: float) -> complex:
    # q² = n² − n_incident² + q_incident². Factor the index
    # difference and retain cos(theta) explicitly: sin(theta) can round
    # to 1 at valid near-grazing angles, losing the normal component.
    if n == n_incident:
        return complex(q_incident)
    normal_squared = math.fsum(((n - n_incident) * (n + n_incident), q_incident * q_incident))
    return cmath.sqrt(complex(normal_squared))


def _admittance_ratio(n: float, q: complex, polarization: str) -> tuple[complex, complex]:
    # Y_s / Y0 = q; Y_p / Y0 = n^2/q. A numerator/denominator pair
    # avoids division by zero for exactly critical transmitted angles.
    if polarization == "s":
        return q, 1 + 0j
    if polarization == "p":
        return complex(n * n), q
    raise ValueError("polarization must be 's' or 'p'")


def _interface(a: tuple[complex, complex], b: tuple[complex, complex]) -> tuple[complex, complex]:
    left, right = a[0] * b[1], b[0] * a[1]
    den = left + right
    if den == 0:
        raise ValueError("singular interface: both normal wave numbers vanish")
    return (left - right) / den, 2 * left / den


def _powers(
    r: complex, t: complex, a: tuple[complex, complex], b: tuple[complex, complex]
) -> PlanarCoefficients:
    incident_y = (a[0] / a[1]).real
    if b[1] == 0:
        # Exact critical p transmission has zero tangential E and zero
        # normal power; do not evaluate infinity times zero.
        transmitted_power = 0.0
    else:
        transmitted_power = (b[0] / b[1]).real / incident_y * abs(t)**2
    return PlanarCoefficients(r, t, abs(r)**2, transmitted_power)


def _angle(theta_rad: float) -> float:
    angle = float(theta_rad)
    if not math.isfinite(angle) or not 0 <= angle < math.pi / 2:
        raise ValueError("incident angle must be finite in [0, pi/2)")
    return angle


def fresnel(n_incident: float, n_transmitted: float, theta_rad: float,
            polarization: str) -> PlanarCoefficients:
    """Tangential E reflection/transmission amplitudes at one plane."""
    n1, n2 = _index(n_incident), _index(n_transmitted)
    theta = _angle(theta_rad)
    q1 = n1 * math.cos(theta)
    a = _admittance_ratio(n1, complex(q1), polarization)
    b = _admittance_ratio(n2, _q(n2, n1, q1), polarization)
    return _powers(*_interface(a, b), a, b)


def dielectric_slab(n_incident: float, n_layer: float, n_exit: float,
                    theta_rad: float, polarization: str,
                    frequency_hz: float, thickness_m: float) -> PlanarCoefficients:
    """Fabry–Pérot scattering with amplitudes at entrance/exit planes.

    The exact internal critical-angle singular limit is excluded; the
    individual interface limit is supported by :func:`fresnel`.
    """
    n1, n2, n3 = _index(n_incident), _index(n_layer), _index(n_exit)
    theta = _angle(theta_rad)
    frequency, thickness = float(frequency_hz), float(thickness_m)
    if not math.isfinite(frequency) or frequency <= 0:
        raise ValueError("frequency_hz must be positive and finite")
    if not math.isfinite(thickness) or thickness <= 0:
        raise ValueError("thickness_m must be positive and finite")
    q1 = n1 * math.cos(theta)
    q2 = _q(n2, n1, q1)
    if q2 == 0:
        raise ValueError("slab at exact internal critical angle is not supported")
    a = _admittance_ratio(n1, complex(q1), polarization)
    b = _admittance_ratio(n2, q2, polarization)
    c = _admittance_ratio(n3, _q(n3, n1, q1), polarization)
    r12, t12 = _interface(a, b)
    r23, t23 = _interface(b, c)
    phase = cmath.exp(1j * (2 * math.pi * frequency / C0) * q2 * thickness)
    den = 1 + r12 * r23 * phase * phase
    r = (r12 + r23 * phase * phase) / den
    t = t12 * t23 * phase / den
    return _powers(r, t, a, c)
