"""Matched guided-mode x absorbing-layer checks, with independent reference."""

import numpy as np
import pytest

from footonics.fdtd import C0, Grid2D, Yee2D
from footonics.fdtd.pml import PML2D
from footonics.waveguide_ports import (
    GuidedMonitor,
    GuidedSource,
    discrete_guide_basis,
    guide_permittivity,
    GuidedPMLDrive,
)

WL = 1.55e-6
F = C0 / WL


def run_guide_pml(pol, multi, cpw=24, thickness_wl=2, side_pml=False):
    """Measure raw and reference-subtracted reflection from an actual pulse."""
    order = 1 if multi else 0
    c = (8 if side_pml else 3) * cpw
    w = round((0.875 if multi else 0.375) * cpw)
    er = np.r_[np.ones(c), np.full(w, 2.25), np.ones(c)]
    # Same source/monitor coordinates, longer domain if absorber doubled.
    dx = WL / cpw
    thickness = thickness_wl * cpw
    nx = (8 + 2 * thickness_wl) * cpw
    g = Grid2D(nx, len(er), dx, dx, 1 / (F * round(2.8 * cpw)))
    sol = Yee2D(g, pol, guide_permittivity(g, pol, er))
    f = F
    basis = discrete_guide_basis(g, pol, er, f)
    start = (thickness_wl + 1) * cpw
    m1 = start + cpw
    m2 = start + 3 * cpw
    # 2-plane reference subtracts incident mode before periodic wrap, with
    # exact source and separate zero-start state, no PML. Convergence check
    # additionally doubles physical absorber thickness at constant peak rate.
    params = dict(
        order=order,
        frequency_hz=f,
        sigma_hz=0.03 * f,
        delay_s=32 / f,
        start=start,
        tones=41,
    )
    reference = GuidedSource.pulse(sol, er, **params, stop=nx - thickness - cpw)
    source = GuidedSource.pulse(sol, er, **params)
    pml = PML2D(
        sol,
        thickness_x=thickness,
        thickness_y=2 * cpw if side_pml else 0,
        target_reflection_power=1e-10 ** (thickness_wl / 2),
        allow_stratified_x=True,
    )
    drive = GuidedPMLDrive(source, pml)
    ref_state = sol.initial_state()
    state = pml.initial_state()
    ref1 = GuidedMonitor(sol, basis, m1)
    ref2 = GuidedMonitor(sol, basis, m2)
    obs1 = GuidedMonitor(sol, basis, m1)
    obs2 = GuidedMonitor(sol, basis, m2)
    for _ in range(round(72 / (F * g.dt))):
        rnext = reference.step(sol, ref_state)
        nxt = drive.step(state)
        ref1.record(ref_state, rnext)
        ref2.record(ref_state, rnext)
        obs1.record(state, nxt)
        obs2.record(state, nxt)
        ref_state = rnext
        state = nxt
    rows = []
    for ratio in (0.97, 1.0, 1.03):
        b = discrete_guide_basis(g, pol, er, F * ratio)
        idx = next(i for i, m in enumerate(b.modes) if m.order == order)
        a1, a2 = ref1.spectrum(b), ref2.spectrum(b)
        z1, z2 = obs1.spectrum(b), obs2.spectrum(b)
        p = a1.forward_power_w_m[idx]
        raw = max(np.sum(z.backward_power_w_m) / p for z in (z1, z2))
        sub = max(
            np.sum(abs(z.backward - a.backward) ** 2) / p
            for z, a in [(z1, a1), (z2, a2)]
        )
        mismatch = max(
            abs(z.forward[idx] / a.forward[idx] - 1) for z, a in [(z1, a1), (z2, a2)]
        )
        rows.append((ratio, raw, sub, mismatch, p))
    return rows, drive.max_discarded_fraction


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_stratified_x_pml_guard(pol):
    er = np.r_[np.ones(6), np.full(6, 2.25), np.ones(6)]
    g = Grid2D(40, len(er), WL / 24, WL / 24, 1 / (70 * F))
    eps = guide_permittivity(g, pol, er)
    solver = Yee2D(g, pol, eps)
    with pytest.raises(ValueError, match="homogeneous"):
        PML2D(solver, thickness_x=5, thickness_y=0)
    PML2D(solver, thickness_x=5, thickness_y=0, allow_stratified_x=True)
    bad = {k: a.copy() for k, a in eps.items()}
    name = "Ez" if pol == "TM_z" else "Ey"
    bad[name][2, 8] += 1
    with pytest.raises(ValueError, match="x-invariant"):
        PML2D(Yee2D(g, pol, bad), thickness_x=5, thickness_y=0, allow_stratified_x=True)
    if pol == "TE_z":
        bad = {k: a.copy() for k, a in eps.items()}
        bad["Ex"][:6, 8] += 1
        with pytest.raises(ValueError, match="isotropic"):
            PML2D(
                Yee2D(g, pol, bad),
                thickness_x=5,
                thickness_y=0,
                allow_stratified_x=True,
            )


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
@pytest.mark.parametrize("multi", [False, True])
def test_stratified_x_pml_measured_packet(pol, multi):
    rows, tail = run_guide_pml(pol, multi, 24)
    assert tail == 0
    for f, raw, sub, err, p in rows:
        assert p > 1e-5
        assert raw <= 1e-4 and sub <= 1e-4 and err <= 0.005
        print(
            f"x PML {pol} multi={multi} cpw=24 f={f} raw={raw:.12g} sub={sub:.12g} complex_error={err:.12g}"
        )


def test_stratified_x_pml_refine_and_double_thickness():
    for cpw, thick in ((32, 2), (24, 4)):
        rows, tail = run_guide_pml("TE_z", True, cpw, thick)
        assert tail == 0
        for f, raw, sub, err, p in rows:
            assert p > 1e-5 and raw <= 1e-4 and sub <= 1e-4 and err <= 0.005
            print(
                f"refined/doubled {cpw=} {thick=} {f=} raw={raw:.12g} sub={sub:.12g} complex_error={err:.12g}"
            )


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_stratified_x_with_y_absorber_and_calibrated_aperture(pol):
    rows, tail = run_guide_pml(pol, False, 24, side_pml=True)
    assert 0 < tail <= 1e-6
    for f, raw, sub, err, p in rows:
        assert p > 1e-5 and raw <= 1e-4 and sub <= 1e-4 and err <= 0.005
        print(
            f"xy PML {pol} {tail=} {f=} raw={raw:.12g} sub={sub:.12g} complex_error={err:.12g}"
        )


def test_aperture_rejects_active_x_plane_and_excessive_y_tails():
    cpw = 24
    c = 3 * cpw
    er = np.r_[np.ones(c), np.full(14, 2.25), np.ones(c)]
    dx = WL / cpw
    g = Grid2D(8 * cpw, len(er), dx, dx, 1 / (70 * F))
    solver = Yee2D(g, "TM_z", guide_permittivity(g, "TM_z", er))
    pml = PML2D(solver, thickness_x=cpw, thickness_y=2 * cpw, allow_stratified_x=True)
    source = GuidedSource.harmonic(solver, er, order=0, frequency_hz=F, start=cpw // 2)
    with pytest.raises(ValueError, match="x PML"):
        GuidedPMLDrive(source, pml)
    source = GuidedSource.harmonic(solver, er, order=0, frequency_hz=F, start=2 * cpw)
    with pytest.raises(ValueError, match="tails"):
        GuidedPMLDrive(source, pml)
