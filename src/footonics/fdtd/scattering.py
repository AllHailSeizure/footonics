"""Reference-plane and flux bookkeeping for x-normal dielectric validation.

Measurements are signed normal powers per metre of invariant z, and
complex tangential electric field amplitudes with exp(i k.x - i omega t)
convention. Incoming and reflected fields must be separately calibrated
at the *same* left plane, and transmitted field/power independently
recorded to the right of the interface or slab. TIR transmission field
may require a near plane while far normal power is measured separately.

The de-embedding wavenumber is the discrete Yee dispersion in each
homogeneous medium, not a fitted spatial phase or a continuum correction
used to hide numerical dispersion. Only exterior propagation is removed;
phase through the slab remains in the measured transmission coefficient.
"""

from __future__ import annotations

from dataclasses import dataclass
import cmath
import math

import numpy as np

from .yee import C0, Grid2D

POWER_ABS_TOL = 0.01
BREWSTER_ABS_TOL = 0.001
ENERGY_BALANCE_ABS_TOL = 0.02
PHASE_TOL_RAD = math.radians(3.0)
PHASE_AMPLITUDE_FLOOR = 1.0e-6
FIELD_MAGNITUDE_ABS_TOL = 0.01
EVANESCENT_MAGNITUDE_REL_TOL = 0.01


def discrete_kx(grid: Grid2D, frequency_hz: float, ky_rad_per_m: float,
                refractive_index: float) -> complex:
    """Outgoing +x discrete Yee wavenumber; evanescent branch decays to +x.

    Applies to homogeneous isotropic media. Reject the spatial or temporal
    Nyquist branch rather than silently aliasing one validation case.
    """
    f, ky, n = frequency_hz, ky_rad_per_m, refractive_index
    if not all(math.isfinite(x) for x in (f, ky, n)) or f <= 0 or n < 1:
        raise ValueError("require positive finite frequency, finite ky and index >= 1")
    omega_dt = 2*math.pi*f*grid.dt
    ky_dy = ky*grid.dy
    if not 0 < omega_dt < math.pi or abs(ky_dy) >= math.pi:
        raise ValueError("frequency or transverse wavenumber outside Nyquist branch")
    vdt = C0*grid.dt/n
    # Use the dispersion relation in dimensionless form to avoid squaring
    # tiny SI length scales in the denominator.
    arg = ((grid.dx/vdt)*math.sin(omega_dt/2))**2 - (
        (grid.dx/grid.dy)*math.sin(ky_dy/2))**2
    if not math.isfinite(arg) or arg >= 1:
        raise ValueError("longitudinal wavenumber outside propagating Nyquist branch")
    if arg >= 0:
        return complex(2*math.asin(math.sqrt(arg))/grid.dx)
    return complex(0.0, 2*math.asinh(math.sqrt(-arg))/grid.dx)


@dataclass(frozen=True)
class PlaneMeasurement:
    """Calibrated complex E and signed normal powers at monitor planes.

    E fields are V/m (same Fourier normalization); incident power > 0
    in W/m; reflected power is negative for propagation toward -x.
    The observation may contain small signed noise in reflected or
    transmitted powers; preserve those values instead of clipping them.
    """

    incident_e: complex
    reflected_e: complex
    transmitted_e: complex
    incident_power_w_m: float
    reflected_power_w_m: float
    transmitted_power_w_m: float
    left_plane_m: float
    transmitted_e_plane_m: float
    transmitted_power_plane_m: float

    def __post_init__(self):
        amplitudes = (self.incident_e, self.reflected_e, self.transmitted_e)
        if any(not cmath.isfinite(value) for value in amplitudes):
            raise ValueError("monitor phasors must be finite")
        real_values = (
            self.incident_power_w_m, self.reflected_power_w_m,
            self.transmitted_power_w_m, self.left_plane_m,
            self.transmitted_e_plane_m, self.transmitted_power_plane_m,
        )
        if not all(math.isfinite(value) for value in real_values):
            raise ValueError("monitor powers and coordinates must be finite")
        if self.incident_power_w_m <= 0 or abs(self.incident_e) == 0:
            raise ValueError("incident reference power and field must be nonzero")


@dataclass(frozen=True)
class ScatteringMeasurement:
    """De-embedded tangential amplitudes and signed-power ratios."""

    reflection: complex
    transmission: complex
    reflectance: float
    transmittance: float

    @property
    def energy_balance_error(self):
        return abs(self.reflectance+self.transmittance-1.0)


def reference_planes(measurement: PlaneMeasurement, *, entrance_m: float,
                     exit_m: float, kx_incident: complex,
                     kx_exit: complex) -> ScatteringMeasurement:
    """Refer r to entrance and t to entrance/exit, retaining slab phase."""
    if not all(math.isfinite(x) for x in (entrance_m, exit_m)):
        raise ValueError("interface coordinates must be finite")
    if not (measurement.left_plane_m < entrance_m <= exit_m
            < min(measurement.transmitted_e_plane_m,
                  measurement.transmitted_power_plane_m)):
        raise ValueError("monitors must lie strictly outside the device reference planes")
    if (not cmath.isfinite(kx_incident) or kx_incident.real <= 0
            or kx_incident.imag != 0 or not cmath.isfinite(kx_exit)
            or kx_exit.real < 0 or kx_exit.imag < 0
            or (kx_exit.real == 0 and kx_exit.imag == 0)):
        raise ValueError("require a propagating incident mode and outgoing exit branch")
    distance_in = entrance_m-measurement.left_plane_m
    distance_out = measurement.transmitted_e_plane_m-exit_m
    # Fields at the reference plane, with forward/backward opposite phase.
    incident = measurement.incident_e*cmath.exp(1j*kx_incident*distance_in)
    reflected = measurement.reflected_e*cmath.exp(-1j*kx_incident*distance_in)
    try:
        transmitted = measurement.transmitted_e*cmath.exp(-1j*kx_exit*distance_out)
    except OverflowError as error:
        raise ValueError("evanescent field monitor too far from reference plane") from error
    values = ScatteringMeasurement(
        reflection=reflected/incident, transmission=transmitted/incident,
        reflectance=-measurement.reflected_power_w_m/measurement.incident_power_w_m,
        transmittance=measurement.transmitted_power_w_m/measurement.incident_power_w_m,
    )
    if (not cmath.isfinite(values.reflection) or not cmath.isfinite(values.transmission)
            or not math.isfinite(values.reflectance)
            or not math.isfinite(values.transmittance)):
        raise ValueError("nonfinite de-embedded scattering coefficients")
    return values


def compare_reference(measured: ScatteringMeasurement, expected, *,
                      brewster: bool = False, evanescent_exit: bool = False) -> dict:
    """Descriptive coefficient errors and separately declared acceptance gates.

    Expected is an independent PlanarCoefficients object from the
    analytic reference module. Near-zero analytical amplitude has no
    defined phase; report that explicitly. If the analytical amplitude
    is nonzero but the numerical phase is undefined, the phase gate fails.
    Three-degree phase tolerance is fixed before production runs and is
    not widened by any measured phase drift or reference-plane uncertainty.
    Magnitude gates are separate: absolute normalized tangential-field
    magnitude errors <= 0.01 for propagating coefficients and reflection,
    relative magnitude error <= 1% for nonzero evanescent transmission.
    Zero transmitted normal power cannot substitute for the evanescent
    field amplitude.
    """
    def phase_error(actual, reference):
        if abs(reference) < PHASE_AMPLITUDE_FLOOR:
            return {"applicable": False, "error_rad": None, "passed": None}
        if abs(actual) < PHASE_AMPLITUDE_FLOOR:
            return {"applicable": True, "error_rad": None, "passed": False}
        angle = abs(cmath.phase(actual/reference))
        return {"applicable": True, "error_rad": angle, "passed": angle <= PHASE_TOL_RAD}

    r_error = abs(measured.reflectance-expected.reflectance)
    t_error = abs(measured.transmittance-expected.transmittance)
    r_tol = BREWSTER_ABS_TOL if brewster else POWER_ABS_TOL
    reflection_phase = phase_error(measured.reflection, expected.reflection)
    transmission_phase = phase_error(measured.transmission, expected.transmission)
    r_magnitude_error = abs(abs(measured.reflection)-abs(expected.reflection))
    t_magnitude_error = abs(abs(measured.transmission)-abs(expected.transmission))
    if evanescent_exit:
        if abs(expected.transmission) < PHASE_AMPLITUDE_FLOOR:
            raise ValueError("evanescent transmission reference magnitude must be nonzero")
        t_magnitude_error /= abs(expected.transmission)
    t_magnitude_tol = (EVANESCENT_MAGNITUDE_REL_TOL if evanescent_exit
                       else FIELD_MAGNITUDE_ABS_TOL)
    magnitude_passed = (r_magnitude_error <= FIELD_MAGNITUDE_ABS_TOL
                        and t_magnitude_error <= t_magnitude_tol)
    return {
        "reflection_magnitude_abs_error": r_magnitude_error,
        "transmission_magnitude_error": t_magnitude_error,
        "transmission_magnitude_error_kind": "relative" if evanescent_exit else "absolute",
        "magnitude_passed": magnitude_passed,
        "reflectance_abs_error": r_error,
        "transmittance_abs_error": t_error,
        "reflection_complex_abs_error": abs(measured.reflection-expected.reflection),
        "transmission_complex_abs_error": abs(measured.transmission-expected.transmission),
        "energy_balance_abs_error": measured.energy_balance_error,
        "reflection_phase": reflection_phase, "transmission_phase": transmission_phase,
        "tolerances": {"reflectance_abs": r_tol, "transmittance_abs": POWER_ABS_TOL,
                       "energy_balance_abs": ENERGY_BALANCE_ABS_TOL,
                       "phase_rad": PHASE_TOL_RAD, "phase_amplitude_floor": PHASE_AMPLITUDE_FLOOR,
                       "reflection_magnitude_abs": FIELD_MAGNITUDE_ABS_TOL,
                       "transmission_magnitude": t_magnitude_tol},
        "passes_single_grid": (
            r_error <= r_tol and t_error <= POWER_ABS_TOL and magnitude_passed
            and measured.energy_balance_error <= ENERGY_BALANCE_ABS_TOL
            and reflection_phase["passed"] is not False
            and transmission_phase["passed"] is not False
        ),
    }
