from dataclasses import replace
import numpy as np
import pytest
from footonics.wdm import (
    F0,
    WAVELENGTH_M,
    N_CORE,
    WIDTH_WL,
    directional_geometry,
    continuum_design,
    _graded_split,
    _lobe_reference,
    _acquire,
    _calibrate,
    _channel_report,
    _qualifies,
    _sampled_passband,
    _linearity,
)
from footonics.reference.coupled import coupled_supermode_betas
from footonics.waveguide_ports import discrete_guide_basis


def test_fixed_physical_geometry_and_independent_root():
    a, b = (directional_geometry(n) for n in (16, 32))
    assert (b.grid.nx, b.grid.ny) == (2 * a.grid.nx, 2 * a.grid.ny)
    assert (
        b.source_index,
        b.left_plane,
        b.right_plane,
        b.device_start,
        b.device_stop,
    ) == tuple(
        2 * i
        for i in (
            a.source_index,
            a.left_plane,
            a.right_plane,
            a.device_start,
            a.device_stop,
        )
    )
    assert np.array_equal(a.lead, np.repeat(b.lead[::2], 1))
    # Both cores run continuously; longitudinal grading only in their gap.
    assert np.all((a.cells == N_CORE**2) == (a.lead == N_CORE**2)[None, :])
    assert np.array_equal(a.cells, a.cells[:, ::-1])
    assert a.cells[a.device_start + a.grid.nx // 4, a.grid.ny // 2] == pytest.approx(
        1.05**2
    )
    for f in (0.75 * F0, 1.25 * F0):
        e, o = coupled_supermode_betas(
            1, N_CORE, WIDTH_WL * WAVELENGTH_M, 0.625 * WAVELENGTH_M, f, "TM_z"
        )
        assert _graded_split(f, 1.0) == pytest.approx(e - o, rel=1e-8)
    assert continuum_design(0.75 * F0)["drop_power_ideal"] > 0.99
    assert continuum_design(1.25 * F0)["drop_power_ideal"] < 0.03
    with pytest.raises(ValueError, match="multiple"):
        directional_geometry(24)
    with pytest.raises(ValueError, match="frequency"):
        continuum_design(0)
    with pytest.raises(ValueError, match="quadrature"):
        continuum_design(F0, samples=1)


def test_qualified_port_localization_and_phase_reference():
    g = directional_geometry(16)
    bases = tuple(
        discrete_guide_basis(g.grid, "TM_z", g.lead, f * F0) for f in g.frequency_ratios
    )
    q, a, loc = _lobe_reference(bases)
    assert np.allclose(abs(q), 1)
    assert np.allclose(abs(a), 1)
    assert np.min(loc) > 0.98
    assert np.max(loc) <= 1 + 1e-8
    assert np.allclose(loc[:, 0], loc[:, 1], atol=1e-8)


def test_sampling_bandwidth_keeps_failed_and_open_brackets():
    # Independent manufactured column, with a failed middle sample and
    # no observed failed sample beyond the high-frequency edge.
    s = np.zeros((4, 5, 2), complex)
    s[0, :, 0] = 1
    s[2, :, 0] = np.sqrt([0.05, 0.09, 0.5, 0.95, 0.99])
    s[2, :, 1] = np.sqrt([0.95, 0.91, 0.5, 0.05, 0.01])
    rows = _channel_report(s, np.arange(1, 6) * F0, (1, 3))
    drop = _sampled_passband(rows, 1, 1)
    assert drop["passing_sample_span_hz"] == [F0, 2 * F0]
    assert drop["lower_failed_sample_hz"] is None
    assert drop["upper_failed_sample_hz"] == 3 * F0
    bar = _sampled_passband(rows, 3, 0)
    assert bar["passing_sample_span_hz"] == [4 * F0, 5 * F0]
    assert bar["lower_failed_sample_hz"] == 3 * F0
    assert bar["upper_failed_sample_hz"] is None


def test_linearity_comparison_does_not_accept_phase_or_power_error():
    r0 = np.zeros((2, 4, 3, 2), complex)
    r2 = r0.copy()
    r0[:, 0, 0, 0] = 1
    r2[:, 0, 2, 0] = np.exp(1j)
    r0[:, 2, 0, 1] = 0.95j
    r2[:, 2, 2, 0] = 0.9 * np.exp(-1j)
    q = r0 + r2
    assert _linearity(q, {0: r0, 2: r2}, (0, 2))["passed"]
    bad = q.copy()
    bad[:, 2, 2, 0] *= np.exp(1j * 0.1)
    assert not _linearity(bad, {0: r0, 2: r2}, (0, 2))["passed"]
    bad = q.copy()
    bad[:, 2, 0, 1] *= 1.03
    assert not _linearity(bad, {0: r0, 2: r2}, (0, 2))["passed"]


def test_physical_dual_tone_finite_device():
    # Actual simultaneous two-tone zero-start Yee/PML experiment, independent
    # from continuum reference, with the same fixed physical geometry.
    g = replace(directional_geometry(16), frequency_ratios=(0.75, 1.25))
    windows, contours, raw_modes, loc, aperture, leak = _acquire(
        g,
        np.array([1.0, np.exp(0.73j)]),
        ramp_periods=12,
        settle_periods=48,
        window_periods=8,
    )
    f = np.array(g.frequency_ratios) * F0
    s = _calibrate(windows)
    rows = _channel_report(s, f, (0, 1))
    assert _qualifies(rows[0], 1) and _qualifies(rows[1], 0)
    assert np.min(loc) > 0.98
    assert aperture < 1e-6 and leak < 1e-10
    assert np.max(abs(abs(windows[-1, 0, :, 0]) ** 2 - 1)) < 0.01
    assert np.max(abs(s - windows[0] / windows[0, 0, :, 0][None, :, None])) < 0.01
    # A separately sampled raw closed contour should balance; do not infer
    # absorption from the missing guided fraction.
    left, right, bottom, top = contours[-1].T
    assert np.max(abs(right - left + top - bottom)) < 0.02
    assert np.isfinite(raw_modes).all()
