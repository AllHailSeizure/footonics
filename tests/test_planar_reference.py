"""Closed-form reference fixtures independent of the FDTD solver."""
import math

import pytest

from footonics.reference.planar import C0, dielectric_slab, fresnel


@pytest.mark.parametrize("pol", ["s", "p"])
def test_normal_interface(pol):
    result = fresnel(1, 1.5, 0, pol)
    assert result.reflection == pytest.approx(-0.2)
    assert result.transmission == pytest.approx(0.8)
    assert result.reflectance == pytest.approx(0.04)
    assert result.transmittance == pytest.approx(0.96)


def test_oblique_and_brewster():
    s = fresnel(1, 1.5, math.pi / 4, "s")
    p = fresnel(1, 1.5, math.pi / 4, "p")
    # Standard power coefficients at 45 degrees. Tangential-p amplitude
    # convention is distinct from the reflected full E basis sign.
    assert s.reflectance == pytest.approx(0.0920133630455244)
    assert p.reflectance == pytest.approx(0.008466458978947491)
    for result in (s, p):
        assert result.reflectance + result.transmittance == pytest.approx(1.0)
    brewster = fresnel(1, 1.5, math.atan(1.5), "p")
    assert abs(brewster.reflection) < 1e-14
    assert brewster.transmittance == pytest.approx(1)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_total_internal_reflection_has_nonzero_evanescent_field(pol):
    result = fresnel(1.5, 1, math.pi / 4, pol)
    assert result.reflectance == pytest.approx(1)
    assert result.transmittance == 0
    assert abs(result.transmission) > 0
    assert abs(result.reflection.imag) > 0.1


@pytest.mark.parametrize("pol", ["s", "p"])
def test_slab_quarter_and_half_wave_complex_coefficients(pol):
    # Independent closed-form Airy special cases: identical exterior media.
    d = 100e-9
    quarter_f = C0 / (4 * 1.5 * d)
    quarter = dielectric_slab(1, 1.5, 1, 0, pol, quarter_f, d)
    r = (1 - 1.5**2) / (1 + 1.5**2)
    t = 2 * 1.5 / (1 + 1.5**2)
    assert quarter.reflection == pytest.approx(r + 0j, abs=1e-13)
    assert quarter.transmission == pytest.approx(1j * t, abs=1e-13)
    assert quarter.reflectance == pytest.approx(r * r)
    assert quarter.transmittance == pytest.approx(t * t)
    half = dielectric_slab(1, 1.5, 1, 0, pol, 2 * quarter_f, d)
    assert abs(half.reflection) < 1e-13
    assert half.transmission == pytest.approx(-1 + 0j, abs=1e-13)
    assert half.transmittance == pytest.approx(1)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_uniform_slab_retains_propagation_phase(pol):
    frequency, thickness, angle = 5e14, 400e-9, 0.6
    coeff = dielectric_slab(1.25, 1.25, 1.25, angle, pol, frequency, thickness)
    phase = 2 * math.pi * frequency / C0 * 1.25 * math.cos(angle) * thickness
    assert abs(coeff.reflection) < 1e-13
    assert coeff.transmission == pytest.approx(complex(math.cos(phase), math.sin(phase)))
    assert coeff.transmittance == pytest.approx(1)


@pytest.mark.parametrize("args", [(0.9, 1.5, 0, "s"), (1, float("nan"), 0, "s"),
                                  (1, 1.5, math.pi/2, "s"), (1, 1.5, 0, "x")])
def test_invalid_interface(args):
    with pytest.raises(ValueError):
        fresnel(*args)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_uniform_near_grazing_retains_incident_normal_component(pol):
    angle = math.pi / 2 - 1e-9
    assert math.sin(angle) == 1
    interface = fresnel(1, 1, angle, pol)
    assert interface.reflection == 0
    assert interface.transmission == 1
    assert interface.reflectance == 0
    assert interface.transmittance == pytest.approx(1)
    frequency, thickness = 5e14, 1e-3
    slab = dielectric_slab(1, 1, 1, angle, pol, frequency, thickness)
    phase = 2 * math.pi * frequency / C0 * math.cos(angle) * thickness
    assert slab.reflection == 0
    assert slab.transmission == pytest.approx(complex(math.cos(phase), math.sin(phase)), abs=1e-14)
    assert slab.transmittance == pytest.approx(1)
