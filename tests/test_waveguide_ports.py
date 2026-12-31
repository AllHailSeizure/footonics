"""Directional modal overlap and actual Yee propagation known-answer controls."""

import math
from dataclasses import replace

import numpy as np
import pytest

from footonics.fdtd import C0, Grid2D, Yee2D
from footonics.reference.slab import slab_modes
from footonics.waveguide_ports import (
    discrete_guide_basis,
    guide_permittivity,
    decompose_guided,
    GuidedSource,
    GuidedMonitor,
    calibrated_modal_transfer,
    GuidedObservationWindow,
    CW_MAX_CONJUGATE_LEAKAGE,
)

WL = 1.55e-6
F = C0 / WL


def fixture(pol, cpw=24, multi=True, clad=2):
    c = clad * cpw
    w = round((0.875 if multi else 0.375) * cpw)
    er = np.r_[np.ones(c), np.full(w, 2.25), np.ones(c)]
    dy = WL / cpw
    g = Grid2D(8 * cpw, len(er), dy, dy, 1 / (F * round(2.8 * cpw)))
    solver = Yee2D(g, pol, guide_permittivity(g, pol, er))
    return solver, er, w * dy


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_directional_overlap_complex_mixture(pol):
    solver, er, _ = fixture(pol)
    basis = discrete_guide_basis(solver.grid, pol, er, F)
    assert len(basis.modes) == 2
    a = np.array([0.3 + 0.4j, -0.7 + 0.1j])
    b = np.array([0.2 - 0.5j, 0.13 + 0.35j])
    e = np.zeros(solver.grid.ny, complex)
    h = e.copy()
    for m, ap, am in zip(basis.modes, a, b):
        assert m.relative_residual < 1e-10
        # Independently superpose counterpropagating port phasors; signed H
        # shifts sign, and samples at adjacent x/time half steps are averaged.
        e += (ap + am) * m.electric
        k = m.beta_rad_m
        w = 2 * math.pi * F
        dt = solver.grid.dt
        dx = solver.grid.dx
        for x in [-dx / 2, dx / 2]:
            for t in [-dt / 2, dt / 2]:
                h += (
                    0.25
                    * m.magnetic
                    * (
                        ap * np.exp(1j * (k * x - w * t))
                        - am * np.exp(1j * (-k * x - w * t))
                    )
                )
    result = decompose_guided(basis, e, h)
    np.testing.assert_allclose(result.forward, a, atol=1e-12)
    np.testing.assert_allclose(result.backward, b, atol=1e-12)
    assert abs(result.unassigned_raw_signed_power_w_m) < 1e-12


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
@pytest.mark.parametrize("freq_ratio", [0.8, 1.0])
def test_exact_staggered_mode_propagation(pol, freq_ratio):
    solver, er, width = fixture(pol, 32)
    g = solver.grid
    f = F * freq_ratio
    basis = discrete_guide_basis(g, pol, er, f)
    assert basis.modes
    refs = slab_modes(1, 1.5, 1, width, f, pol)
    for m in basis.modes:
        assert (
            abs(m.beta_rad_m - refs[m.order].beta_rad_m) / refs[m.order].beta_rad_m
            < 0.005
        )
    mode = basis.modes[-1]
    source = GuidedSource.harmonic(
        solver, er, order=mode.order, frequency_hz=f, start=8, stop=g.nx - 8
    )
    state = source.initial_state()
    mon1 = GuidedMonitor(solver, basis, 32)
    mon2 = GuidedMonitor(solver, basis, 64)
    # Integer DFT window: dt=1/(90 f0), at .8 f0 225 samples=2 cycles.
    steps = round(2 / (f * g.dt)) if freq_ratio == 0.8 else round(2 / (f * g.dt))
    # At .8 frequency, 90/0.8=112.5 steps/cycle; 2 cycles exact.
    assert abs(steps * f * g.dt - 2) < 1e-12
    for _ in range(steps):
        after = source.step(solver, state)
        mon1.record(state, after)
        mon2.record(state, after)
        state = after
    a, b = mon1.spectrum(), mon2.spectrum()
    idx = next(i for i, m in enumerate(basis.modes) if m.order == mode.order)
    assert a.forward_power_w_m[idx] == pytest.approx(1, rel=1e-9)
    assert b.forward_power_w_m[idx] == pytest.approx(1, rel=1e-9)
    assert np.sum(a.backward_power_w_m) < 1e-18
    assert abs(a.unassigned_raw_signed_power_w_m) < 1e-10
    phase = np.angle(
        b.forward[idx] / a.forward[idx] * np.exp(-1j * mode.beta_rad_m * 32 * g.dx)
    )
    assert abs(phase) < 1e-9


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
@pytest.mark.parametrize("multi", [False, True])
def test_actual_zero_start_delayed_packet(pol, multi):
    solver, er, width = fixture(pol, 32, multi=multi, clad=3)
    g = solver.grid
    order = 1 if multi else 0
    basis = discrete_guide_basis(g, pol, er, F)
    source = GuidedSource.pulse(
        solver,
        er,
        order=order,
        frequency_hz=F,
        sigma_hz=0.03 * F,
        delay_s=32 / F,
        start=8,
        stop=g.nx - 8,
        tones=41,
    )
    state = solver.initial_state()
    # Zero fields, not masked initialization. Packet recurrence 111 cycles;
    # end at 64 cycles, after both port transits and before recurrence.
    a = GuidedMonitor(solver, basis, 32)
    b = GuidedMonitor(solver, basis, 64)
    for _ in range(round(64 / (F * g.dt))):
        after = source.step(solver, state)
        a.record(state, after)
        b.record(state, after)
        state = after
    # Verify actual waveguide launch/measurement at three resolved tones
    # throughout the usable band, with correct frequency-specific modes.
    for ratio in (0.97, 1.0, 1.03):
        at = discrete_guide_basis(g, pol, er, F * ratio)
        mode = at.select(order)
        idx = next(i for i, m in enumerate(at.modes) if m.order == order)
        u, v = a.spectrum(at), b.spectrum(at)
        p = u.forward_power_w_m[idx]
        assert p > 1e-5
        transfer = calibrated_modal_transfer(
            u, v, order, incident_floor_w_m=1e-5, measurement="pulse"
        )
        assert transfer.usable and transfer.power_ratio == pytest.approx(1, rel=0.01)
        for z in (u, v):
            desired = z.forward_power_w_m[idx]
            other = np.sum(np.delete(z.forward_power_w_m, idx))
            assert desired / (desired + other) >= 0.99
            assert np.sum(z.backward_power_w_m) / desired < 0.01
            assert abs(z.unassigned_raw_signed_power_w_m) / desired < 0.01
        principal = np.angle(v.forward[idx] / u.forward[idx])
        expected = slab_modes(1, 1.5, 1, width, F * ratio, pol)[order].beta_rad_m
        length = 32 * g.dx
        measured = (
            principal
            + 2 * math.pi * round((expected * length - principal) / (2 * math.pi))
        ) / length
        beta_error = abs(measured - expected) / expected
        assert beta_error < 0.005
        phase = np.angle(
            v.forward[idx] / u.forward[idx] * np.exp(-1j * mode.beta_rad_m * length)
        )
        assert abs(phase) < math.radians(3)
        purity = min(
            z.forward_power_w_m[idx] / np.sum(z.forward_power_w_m) for z in (u, v)
        )
        backward = max(
            np.sum(z.backward_power_w_m) / z.forward_power_w_m[idx] for z in (u, v)
        )
        residual = max(
            abs(z.unassigned_raw_signed_power_w_m) / z.forward_power_w_m[idx]
            for z in (u, v)
        )
        print(
            f"{pol} multi={multi} f/f0={ratio}: desired={purity:.12g} backward={backward:.12g} raw_residual={residual:.12g} transmission={transfer.power_ratio:.12g} phase_deg={math.degrees(phase):.12g} beta_error={beta_error:.12g}"
        )


def test_invalid_port_material_and_cutoff():
    solver, er, _ = fixture("TM_z")
    g = solver.grid
    with pytest.raises(ValueError):
        discrete_guide_basis(g, "TM_z", er, 0.5 / g.dt)
    er_bad = er.copy()
    er_bad[-1] = 1.1
    with pytest.raises(ValueError):
        discrete_guide_basis(g, "TM_z", er_bad, F)
    with pytest.raises(ValueError):
        GuidedSource.harmonic(solver, er, order=100, frequency_hz=F, start=8)
    basis = discrete_guide_basis(g, "TM_z", er, F)
    solver_bad = Yee2D(g, "TM_z", 1)
    with pytest.raises(ValueError):
        GuidedMonitor(solver_bad, basis, 8)


def test_calibrated_ref_floor_and_phase():
    solver, er, _ = fixture("TM_z")
    basis = discrete_guide_basis(solver.grid, "TM_z", er, F)
    m = basis.select(0)
    c = math.cos(m.beta_rad_m * solver.grid.dx / 2) * math.cos(
        math.pi * F * solver.grid.dt
    )
    a = decompose_guided(basis, m.electric, c * m.magnetic)
    b = decompose_guided(
        basis, (0.5 + 0.25j) * m.electric, (0.5 + 0.25j) * c * m.magnetic
    )
    with pytest.raises(ValueError, match="requires recorded observation windows"):
        calibrated_modal_transfer(a, b, 0)
    r = calibrated_modal_transfer(
        a, b, 0, reference_band_peak_w_m=1.0, measurement="phasor"
    )
    assert r.usable and r.amplitude == pytest.approx(0.5 + 0.25j)
    assert r.power_ratio == pytest.approx(0.3125)
    assert r.measurement == "phasor" and r.cw_conjugate_leakage is None
    small = decompose_guided(basis, 1e-8 * m.electric, 1e-8 * c * m.magnetic)
    r = calibrated_modal_transfer(
        small, b, 0, reference_band_peak_w_m=1.0, measurement="phasor"
    )
    assert not r.usable and np.isnan(r.power_ratio)


@pytest.mark.parametrize("count", [144, 180, 306, 738, 1458])
def test_actual_cw_window_qualification(count):
    """The lossless Yee reproduction in #43, not a mocked phasor ratio."""
    er = np.r_[np.ones(48), np.full(12, 2.25), np.ones(48)]
    dx = WL / 24
    g = Grid2D(64, len(er), dx, dx, 1 / (72 * F))
    solver = Yee2D(g, "TM_z", guide_permittivity(g, "TM_z", er))
    basis = discrete_guide_basis(g, "TM_z", er, F)
    source = GuidedSource.harmonic(solver, er, order=0, frequency_hz=F, start=2, stop=60)
    state = source.initial_state()
    monitors = [GuidedMonitor(solver, basis, i) for i in (6, 13)]
    for _ in range(count):
        nxt = source.step(solver, state)
        for monitor in monitors:
            monitor.record(state, nxt)
        state = nxt
    ref, out = [m.spectrum() for m in monitors]
    assert ref.window == out.window == GuidedObservationWindow(0, count, g.dt)
    result = calibrated_modal_transfer(ref, out, 0)
    omega_dt = 2 * math.pi * F * g.dt
    independent_leakage = abs(np.mean(np.exp(2j * omega_dt * np.arange(count))))
    assert result.cw_conjugate_leakage == pytest.approx(independent_leakage, abs=1e-14)
    expected = np.exp(1j * basis.select(0).beta_rad_m * 7 * dx)
    if count in (144, 180):
        assert result.usable
        assert result.amplitude == pytest.approx(expected, abs=1e-10)
        assert result.power_ratio == pytest.approx(1, abs=1e-10)
        assert result.cw_relative_power_error_bound < 1e-12
    else:
        # Raw coefficients have NOT been clipped or 'corrected'; the exact
        # lossless CW signal is rejected when it cannot meet the image bound.
        raw = abs(out.forward[0] / ref.forward[0]) ** 2
        expected_raw = {306: 1.0597676968, 738: 1.0250082362, 1458: 1.0126962110}
        assert raw == pytest.approx(expected_raw[count], abs=1e-9)
        assert not result.usable and np.isnan(result.power_ratio)
        assert np.isnan(result.amplitude)
        assert result.cw_relative_power_error_bound is None
        assert result.cw_conjugate_leakage > CW_MAX_CONJUGATE_LEAKAGE


@pytest.mark.parametrize(
    "cycles,remainder,usable", [(14, 1, False), (15, 1, True), (15, 0, True)]
)
def test_independent_real_tone_image_bound(cycles, remainder, usable):
    """Direct analytic E/H signals, nonzero start and distinct plane phases."""
    solver, er, _ = fixture("TE_z")
    basis = discrete_guide_basis(solver.grid, "TE_z", er, F)
    mode = basis.select(0)
    dt = solver.grid.dt
    # One sample/cycle-grid remainder: leakage is 1/N, either side of 1e-3.
    samples_per_cycle = round(1 / (F * dt))
    count = cycles * samples_per_cycle + remainder
    n = np.arange(19, 19 + count)
    ewt = np.exp(2j * math.pi * F * dt * n)
    window = GuidedObservationWindow(19, count, dt)
    c = math.cos(mode.beta_rad_m * solver.grid.dx / 2) * math.cos(math.pi * F * dt)
    a, b = 0.8 * np.exp(0.35j), 0.3 * np.exp(-0.8j)

    def received(z):
        # Explicit time-domain real samples; independent DFT sum.
        raw = 2 * np.mean(np.real(z * np.conj(ewt)) * ewt)
        return replace(
            decompose_guided(basis, raw * mode.electric, raw * c * mode.magnetic),
            window=window,
        )

    ref, out = received(a), received(b)
    result = calibrated_modal_transfer(ref, out, 0)
    assert result.cw_conjugate_leakage == pytest.approx(
        abs(np.mean(ewt**2)), abs=2e-14
    )
    assert bool(result.usable) == usable
    if usable:
        error = abs(result.power_ratio / abs(b / a) ** 2 - 1)
        assert error <= result.cw_relative_power_error_bound + 1e-12
        angle_error = abs(np.angle(result.amplitude / (b / a)))
        assert angle_error <= 2 * math.asin(result.cw_conjugate_leakage) + 1e-12
    else:
        assert np.isnan(result.power_ratio)
    # Pulse path retains the historical finite-window coefficient, not the
    # pure-CW bound. These samples test the estimator, not pulse completion.
    with pytest.raises(ValueError, match="requires externally supplied phasors"):
        calibrated_modal_transfer(ref, out, 0, measurement="phasor")
    pulse = calibrated_modal_transfer(ref, out, 0, measurement="pulse")
    assert pulse.usable
    assert pulse.amplitude == pytest.approx(out.forward[0] / ref.forward[0])
    assert pulse.measurement == "pulse"
    assert pulse.cw_conjugate_leakage is None
    assert pulse.cw_relative_power_error_bound is None


@pytest.mark.parametrize("measurement", ["cw", "pulse"])
def test_modal_transfer_rejects_incompatible_windows(measurement):
    solver, er, _ = fixture("TM_z")
    basis = discrete_guide_basis(solver.grid, "TM_z", er, F)
    source = GuidedSource.harmonic(
        solver, er, order=0, frequency_hz=F, start=8, stop=solver.grid.nx - 8
    )
    always, delayed = [GuidedMonitor(solver, basis, x) for x in (32, 64)]
    state = source.initial_state()
    count = round(2 / (F * solver.grid.dt))
    before = None
    for i in range(count + 1):
        nxt = source.step(solver, state)
        if i < count:
            always.record(state, nxt)
        if i >= 1:
            delayed.record(state, nxt)
        if i == count - 1:
            before = delayed.spectrum()
        state = nxt
    ref, shifted = always.spectrum(), delayed.spectrum()
    for incompatible in (
        shifted,
        before,
        replace(ref, window=replace(ref.window, sample_count=count - 1)),
        replace(ref, window=replace(ref.window, dt_s=ref.window.dt_s / 2)),
        replace(ref, window=None),
    ):
        with pytest.raises(ValueError, match="window mismatch"):
            calibrated_modal_transfer(ref, incompatible, 0, measurement=measurement)


def test_cw_leakage_near_dc_and_nyquist():
    # At either alias the conjugate image is nearly indistinguishable from
    # the desired tone, despite the long record. The gate must not admit it.
    window = GuidedObservationWindow(0, 1009, 1.0)
    for frequency in (1e-12, 0.5 - 1e-12):
        assert window.conjugate_leakage(frequency) == pytest.approx(1, abs=1e-12)
    for frequency in (0, 0.5):
        with pytest.raises(ValueError, match="DC and Nyquist"):
            window.conjugate_leakage(frequency)


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_unresolved_yee_mode_identity_preserves_other_orders(pol):
    """Actual Yee eigensystems; no mocked eigenpairs or arbitrary parity test."""
    dx = WL / 16
    outer = np.ones(96)
    core = np.full(6, 2.25)

    def basis(er):
        g = Grid2D(32, len(er), dx, dx, 1 / (45 * F))
        return discrete_guide_basis(g, pol, er, F)

    close = basis(np.r_[outer, core, np.ones(16), core, outer])
    assert tuple(m.order for m in close.modes) == (0, 1)
    assert not close.unresolved_identity_orders
    assert close.select(0).beta_rad_m > close.select(1).beta_rad_m
    for m in close.modes:
        reflected = (
            np.roll(m.electric[::-1], 1) if pol == "TM_z" else m.electric[::-1]
        )
        expected_parity = 1 if m.order == 0 else -1
        assert (
            np.linalg.norm(m.electric - expected_parity * reflected)
            / np.linalg.norm(m.electric)
            < 1e-7
        )

    far = basis(np.r_[outer, core, np.ones(128), core, outer])
    assert not far.modes
    assert far.unresolved_identity_orders == (0, 1)
    for order in (0, 1):
        with pytest.raises(ValueError, match="unresolved individual identity"):
            far.select(order)

    solver = Yee2D(far.grid, pol, guide_permittivity(far.grid, pol, far.epsilon_r))
    with pytest.raises(ValueError, match="unresolved individual identity"):
        GuidedSource.harmonic(
            solver, far.epsilon_r, order=0, frequency_hz=F, start=4, stop=28
        )

    # A weaker third guide adds a lower separated mode; never renumber it
    # after removing the unresolved upper pair.
    three = basis(
        np.r_[
            outer,
            core,
            np.ones(128),
            np.full(6, 1.3**2),
            np.ones(128),
            core,
            outer,
        ]
    )
    assert three.unresolved_identity_orders == (0, 1)
    assert tuple(m.order for m in three.modes) == (2,)
    assert three.select(2).relative_residual < 1e-10
    with pytest.raises(ValueError, match="unresolved individual identity"):
        three.select(0)
