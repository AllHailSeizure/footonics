"""Independent numerical controls for dielectric geometry and phase bookkeeping."""
import cmath
from dataclasses import dataclass
import math

import numpy as np
import pytest

from footonics.fdtd import C0, Grid2D, Yee2D
from footonics.fdtd.materials import PlanarDielectric
from footonics.fdtd.scattering import (
    PlaneMeasurement, ScatteringMeasurement, compare_reference,
    discrete_kx, reference_planes,
)


@pytest.mark.parametrize("boundary", ["pec", "periodic"])
def test_grid_aligned_material_samples(boundary):
    grid = Grid2D(6, 3, 2.0, 1.0, 1e-10, boundary)
    # Six 2m wide cells; interfaces x=4 and x=10. eps=(1,4,2.25).
    material = PlanarDielectric((4, 10), (1, 2, 1.5))
    np.testing.assert_array_equal(material.cell_permittivity(grid), [1, 1, 4, 4, 4, 2.25])
    tm = material.sample(grid, "TM_z")
    te = material.sample(grid, "TE_z")
    np.testing.assert_array_equal(te["Ex"][:, 0], [1, 1, 4, 4, 4, 2.25])
    nodes = ([1, 1, 2.5, 4, 4, 3.125, 2.25] if boundary == "pec"
             else [1.625, 1, 2.5, 4, 4, 3.125])
    np.testing.assert_array_equal(tm["Ez"][:, 0], nodes)
    np.testing.assert_array_equal(te["Ey"][:, 0], nodes)
    for fields, mode in ((tm, "TM_z"), (te, "TE_z")):
        assert all(a.shape == grid.shape(name) for name,a in fields.items())
        solver = Yee2D(grid, mode, fields)
        assert solver.step(solver.initial_state()).step_index == 1


def test_pml_seam_policy_not_a_periodic_material_average():
    grid = Grid2D(8, 3, 1.0, 1.0, 1e-10)
    material = PlanarDielectric((4,), (1, 1.5))
    for mode, component in (("TM_z", "Ez"), ("TE_z", "Ey")):
        pml = material.sample(grid, mode, edge_sampling="pml")
        np.testing.assert_array_equal(pml[component][:, 0], [1, 1, 1, 1, 1.625, 2.25, 2.25, 2.25])
        assert material.sample(grid, mode)[component][0,0] == 1.625


@pytest.mark.parametrize("edges,indices", [
    ((4, 3), (1, 2, 1)), ((4, 4), (1, 2, 1)),
    ((0,), (1, 2)), ((1,), (1,)), ((1,), (0.9, 2)),
    ((1,), (1, float("inf"))),
])
def test_invalid_layer_geometry(edges, indices):
    with pytest.raises(ValueError):
        PlanarDielectric(edges, indices)


def test_interface_cannot_silently_shift_when_refining():
    material = PlanarDielectric((1.0,), (1.0, 1.5))
    for scale in (1, 2, 4):
        grid = Grid2D(6*scale, 4*scale, 0.5/scale, 0.6/scale, 1e-10/scale)
        assert material.cell_permittivity(grid)[2*scale] == 2.25
        assert material.cell_permittivity(grid)[2*scale-1] == 1
    with pytest.raises(ValueError, match="coincide"):
        PlanarDielectric((1.05,), (1, 1.5)).cell_permittivity(grid)


def test_discrete_kx_known_axial_and_evanescent():
    # In axial 1D propagation the known solution is kx=2 asin(sin(wdt/2)/S)/dx.
    # Choose S=.5 and wdt=pi/6, then sin(kx*dx/2)=2 sin(pi/12).
    grid = Grid2D(20, 20, 1e-7, 1e-7, 0.5e-7/C0)
    f = 1/(12*grid.dt)
    assert discrete_kx(grid, f, 0, 1) == pytest.approx(
        2*math.asin(2*math.sin(math.pi/12))/grid.dx
    )
    # A known transverse branch: choose sin(ky*dy/2)=sqrt(3)/2,
    # so this frequency's longitudinal dispersion has negative argument.
    ky = 2*math.pi/(3*grid.dy)
    expected = 1j*2*math.asinh(math.sqrt(0.75-4*math.sin(math.pi/12)**2))/grid.dx
    assert discrete_kx(grid, f, ky, 1) == pytest.approx(expected)
    with pytest.raises(ValueError, match="Nyquist"):
        discrete_kx(grid, f, math.pi/grid.dy, 1)


def test_analytic_phase_at_interface_and_slab_exit():
    # Field reference r=-0.2, t=0.6+0.3j (synthetic slab phase).
    # left plane x=1, entrance=2, exit=5, right plane x=7.
    # k_in=pi/2, k_out=pi/4: incoming ref -> left factor -i,
    # reflection ref -> left i, transmission exit -> right i.
    measurement = PlaneMeasurement(-1j, -.2j, -.3+.6j, 2.0, -.08, 1.92,
                                   1, 7, 8)
    measured = reference_planes(measurement, entrance_m=2, exit_m=5,
                                kx_incident=math.pi/2,
                                kx_exit=math.pi/4)
    assert measured.reflection == pytest.approx(-.2)
    assert measured.transmission == pytest.approx(.6+.3j)
    assert measured.reflectance == pytest.approx(.04)
    assert measured.transmittance == pytest.approx(.96)
    assert measured.energy_balance_error == pytest.approx(0)


def test_evanescent_deembedding_and_signed_noise():
    # e^(-2*x) decay of nonzero interface field; far normal power ~0.
    measurement = PlaneMeasurement(1, -.5, 0.4*math.exp(-2), 1, -1, -.0002,
                                   1, 3, 6)
    actual = reference_planes(measurement, entrance_m=2, exit_m=2,
                              kx_incident=2*math.pi, kx_exit=2j)
    assert actual.transmission == pytest.approx(.4)
    assert actual.reflectance == 1
    assert actual.transmittance == -.0002  # do not clip signed numerical noise


def test_phase_and_power_gates_are_independent():
    @dataclass
    class Expected:
        reflection: complex
        transmission: complex
        reflectance: float
        transmittance: float
    expected = Expected(-0.2, 0.8, .04, .96)
    actual = ScatteringMeasurement(-0.2j, .8, .04, .96)
    result = compare_reference(actual, expected)
    assert result["reflectance_abs_error"] == 0
    assert result["energy_balance_abs_error"] == 0
    assert not result["passes_single_grid"]
    expected = Expected(0, 1, 0, 1)
    actual = ScatteringMeasurement(.01, 1, .0005, .9995)
    result = compare_reference(actual, expected, brewster=True)
    assert result["passes_single_grid"]
    assert not result["reflection_phase"]["applicable"]
    actual = ScatteringMeasurement(.01, 1, .0011, .9989)
    assert not compare_reference(actual, expected, brewster=True)["passes_single_grid"]


def test_evanescent_transmission_magnitude_is_not_a_zero_power_proxy():
    from footonics.reference.planar import fresnel
    exact = fresnel(1.5, 1.0, math.pi/4, "s")
    correct = ScatteringMeasurement(exact.reflection, exact.transmission, 1, 0)
    result = compare_reference(correct, exact, evanescent_exit=True)
    assert result["passes_single_grid"]
    # Power and phase are exact but the evanescent E magnitude is 99% wrong.
    tiny = ScatteringMeasurement(exact.reflection, .01*exact.transmission, 1, 0)
    result = compare_reference(tiny, exact, evanescent_exit=True)
    assert result["reflectance_abs_error"] == 0
    assert result["transmittance_abs_error"] == 0
    assert result["transmission_phase"]["passed"]
    assert result["transmission_magnitude_error"] == pytest.approx(.99)
    assert not result["passes_single_grid"]


def test_propagating_tangential_field_magnitude_is_independent_gate():
    from footonics.reference.planar import fresnel
    exact=fresnel(1, 1.5, 0, "s")
    wrong=ScatteringMeasurement(exact.reflection,.5*exact.transmission,
                                exact.reflectance,exact.transmittance)
    result=compare_reference(wrong,exact)
    assert result["reflection_phase"]["passed"]
    assert result["transmission_phase"]["passed"]
    assert not result["magnitude_passed"]
    assert not result["passes_single_grid"]
