"""Independent matrix/stagger/flux checks for the reference eigenmode API."""
import math

import numpy as np
import pytest

from footonics.fdtd.yee import C0, EPSILON0, MU0
from footonics.waveguide import transverse_operators, solve_modes


def test_asymmetric_small_operator_known_answer():
    # k0*dy=1/2, four cells e=[1,4,9,1]. Ez unknowns are three
    # vertices. Their material samples are 5/2,13/2,5. The constants
    # below were calculated directly from the differential equations.
    dy = 0.2e-6
    f = C0/(4*math.pi*dy)
    e = [1, 4, 9, 1]
    a, b = transverse_operators(e, dy, f, "TM_z")
    np.testing.assert_allclose(a, [[-1.375,1,0],[1,-0.375,1],
                                   [0,1,-0.75]], atol=2e-15)
    np.testing.assert_array_equal(b, np.ones(3))
    # Hz cell flux: left/right walls have zero flux. Internal face
    # inverse eps are .4, 2/13, .2. q0²=1/4.
    expected = [[0.25-0.4,0.4,0,0],
                [0.4,0.25-0.4-2/13,2/13,0],
                [0,2/13,0.25-2/13-0.2,0.2],
                [0,0,0.2,0.25-0.2]]
    a, b = transverse_operators(e, dy, f, "TE_z")
    np.testing.assert_allclose(a, expected, atol=2e-15)
    np.testing.assert_allclose(b, [1,1/4,1/9,1])
    np.testing.assert_array_equal(a, a.T)
    # Generalized operator B^-1 A is self-adjoint in the B norm.
    v = np.array([2.,-3.,4.,5.]); u = np.array([1.,0.,-2.,3.])
    assert np.dot(b*u,(a@v)/b) == pytest.approx(np.dot(b*v,(a@u)/b))


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_mode_bound_flux_and_fields(pol):
    dy = 0.025e-6
    f = C0/1.55e-6
    er = np.r_[np.ones(100), np.full(64, 2.25),np.ones(100)]
    sol = solve_modes(er, dy, f, pol)
    assert sol.guided
    mode = sol.guided[0]
    assert mode.qualification == "guided"
    assert mode.parity == "even"
    assert 1 < mode.effective_index < 1.5
    assert mode.relative_residual < 1e-10
    assert mode.power_w_per_m == pytest.approx(1,abs=1e-12)
    assert 0 < mode.core_power_fraction < 1
    assert min(mode.cladding_decay_lengths) >= 5
    assert mode.y_vertices_m.shape == (265,)
    assert mode.y_centres_m.shape == (264,)
    omega = 2*math.pi*f
    fields = mode.fields
    # Phasor Maxwell equations checked at the actual staggered locations,
    # independent power integral, not the mode's self-reported normalization.
    if pol == "TM_z":
        ez, hx, hy = (fields[k] for k in ("Ez","Hx","Hy"))
        assert ez[0] == ez[-1] == 0
        np.testing.assert_allclose(1j*omega*MU0*hx, np.diff(ez)/dy)
        np.testing.assert_allclose(1j*omega*MU0*hy, -1j*mode.beta_rad_m*ez)
        assert -0.5*dy*np.real(np.vdot(hy,ez)) == pytest.approx(1,abs=1e-12)
        raw=ez[1:-1]
    else:
        hz, ex, ey = (fields[k] for k in ("Hz","Ex","Ey"))
        assert ex.shape == (265,)
        assert ex[0] == ex[-1] == 0
        derivative = np.diff(hz)/dy
        # At the even mode centre the physical derivative is zero. Use an
        # absolute roundoff budget relative to peak derivative, not pointwise
        # relative error of two nearly cancelling floating-point values.
        np.testing.assert_allclose(-1j*omega*EPSILON0*(er[1:]+er[:-1])/2*ex[1:-1],
                                   derivative, rtol=1e-12,
                                   atol=1e-13*np.max(np.abs(derivative)))
        np.testing.assert_allclose(-1j*omega*EPSILON0*er*ey,
                                   -1j*mode.beta_rad_m*hz)
        assert 0.5*dy*np.real(np.vdot(hz,ey)) == pytest.approx(1,abs=1e-12)
        raw=hz
    a,b=transverse_operators(er,dy,f,pol)
    q2=(mode.beta_rad_m*dy)**2
    assert np.linalg.norm(a@raw-q2*b*raw)/np.linalg.norm(q2*b*raw)<1e-10
    assert all(not x.flags.writeable for x in fields.values())
    # Modes are power ordered by descending beta, and signed parity is meaningful.
    betas=np.array([m.beta_rad_m for m in sol.guided])
    assert np.all(np.diff(betas)<0)
    if len(sol.guided)>1:
        low=sol.guided[1]
        assert low.parity == "odd"
        if pol == "TM_z":
            overlap=dy*np.vdot(raw,low.fields["Ez"][1:-1])
        else:
            overlap=dy*np.vdot(raw/er,low.fields["Hz"])
        assert abs(overlap) < 1e-8 * dy*np.linalg.norm(raw)*np.linalg.norm(
            low.fields["Ez"][1:-1] if pol == "TM_z" else low.fields["Hz"])


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_homogeneous_and_undercladded_box_rejected(pol):
    dy=0.025e-6
    f=C0/1.55e-6
    homogeneous=solve_modes(np.ones(24)*2.25,dy,f,pol)
    assert not homogeneous.guided and not homogeneous.unresolved
    thin_clad=solve_modes(np.r_[np.ones(2),np.full(64,2.25),np.ones(2)],dy,f,pol)
    assert not thin_clad.guided
    assert thin_clad.unresolved
    assert all(m.qualification=="unresolved_cladding" for m in thin_clad.unresolved)


@pytest.mark.parametrize("profile", [[1,1,1], [1,0.5,1,1], [1,1,np.nan,1],
                                    [1,1,1,np.inf], [1+2j]*4, [True]*4])
def test_reject_invalid_profile(profile):
    with pytest.raises(ValueError):
        solve_modes(profile,0.1e-6,1e14,"TM_z")


@pytest.mark.parametrize("dy,f,pol", [(0,1e14,"TM_z"),(1e-7,0,"TM_z"),
                                    (1e-7,1e14,"TE"),(1e-7,float("inf"),"TE_z")])
def test_reject_invalid_parameters(dy,f,pol):
    with pytest.raises(ValueError):
        transverse_operators([1,2,2,1],dy,f,pol)


def test_min_cladding_gate_not_relaxed():
    with pytest.raises(ValueError):
        solve_modes([1,2,2,1],1e-7,1e14,"TM_z",min_cladding_decay=1)

@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_asymmetric_bound_modes_require_both_claddings(pol):
    dy=0.03e-6
    f=C0/1.55e-6
    er=np.r_[np.ones(100),np.full(50,2.25),np.full(100,1.33**2)]
    sol=solve_modes(er,dy,f,pol)
    assert sol.guided
    for mode in sol.guided:
        assert 1.33 < mode.effective_index < 1.5
        assert mode.parity is None
        k0=2*math.pi*f/C0
        q2=(mode.beta_rad_m*dy)**2
        expected=[200*math.asinh(math.sqrt(q2-(k0*dy)**2*edge)/2)
                  for edge in (1.,1.33**2)]
        np.testing.assert_allclose(mode.cladding_decay_lengths,expected,rtol=1e-12)
    short=solve_modes(np.r_[np.ones(100),np.full(50,2.25),np.full(2,1.33**2)],dy,f,pol)
    assert not short.guided
    assert short.unresolved


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_unresolved_individual_mode_identity(pol):
    """Far-separated identical guides have an unresolved numerical splitting."""
    wl = 1.55e-6
    f = C0 / wl
    dy = wl / 16
    outer = np.ones(96)
    core = np.full(6, 2.25)

    close = np.r_[outer, core, np.ones(16), core, outer]
    resolved = solve_modes(close, dy, f, pol)
    assert len(resolved.guided) == 2
    assert [m.parity for m in resolved.guided] == ["even", "odd"]
    assert not resolved.unresolved

    far = np.r_[outer, core, np.ones(128), core, outer]
    clustered = solve_modes(far, dy, f, pol)
    assert not clustered.guided
    assert len(clustered.unresolved) == 2
    assert all(m.qualification == "unresolved_identity" for m in clustered.unresolved)
    # These are still physically plausible, decaying, unit-power candidates.
    # Their pairwise eigenvalue separation is numerically unresolved.
    a, b = transverse_operators(far, dy, f, pol)
    sym = a / np.sqrt(b[:, None] * b[None, :])
    q2 = []
    residuals = []
    for m in clustered.unresolved:
        assert min(m.cladding_decay_lengths) >= 5
        assert m.relative_residual < 1e-10
        assert m.power_w_per_m == pytest.approx(1, abs=1e-12)
        raw = m.fields["Ez"][1:-1] if pol == "TM_z" else m.fields["Hz"]
        v = np.sqrt(b) * raw
        v /= np.linalg.norm(v)
        lam = (m.beta_rad_m * dy) ** 2
        q2.append(lam)
        residuals.append(np.linalg.norm(sym @ v - lam * v))
    # Check uncertainty overlap, not a LAPACK-specific parity or tiny splitting.
    rounding = 64 * np.finfo(float).eps * max(1, np.linalg.norm(sym, np.inf))
    assert abs(q2[0] - q2[1]) <= sum(residuals) + 2 * rounding
