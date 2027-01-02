"""Independent Fourier and physical modal receiver known-answer tests."""

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from footonics.fdtd import C0, Grid2D, Yee2D
from footonics.receiver import (
    Channel,
    calibrated_band_transfer,
    incoherent_power,
    SpectralGrid,
    compare_waveforms,
    coherent_sum,
    power_metrics,
    receive_modal_band,
    receive_monitor,
)
from footonics.waveguide_ports import (
    GuidedSource,
    GuidedMonitor,
    guided_phase_gauge,
    guide_permittivity,
    discrete_guide_basis,
    decompose_guided,
)


@pytest.mark.parametrize("n", [7, 8])
def test_independent_fourier_parseval_and_real_delay(n):
    grid = SpectralGrid(100e12 + np.arange(n) * 1e12)
    a = np.array([1 + 0.1j * k for k in range(n)])
    t, signal = grid.envelope(a, 2 * n)
    direct = (
        np.exp(-2j * np.pi * t[:, None] * (grid.frequencies_hz - grid.carrier_hz)) @ a
    )
    np.testing.assert_allclose(signal, direct, atol=1e-12)
    assert np.mean(abs(signal) ** 2) == pytest.approx(np.sum(abs(a) ** 2))
    delay = 0.25 * grid.period_s
    b = 0.7j * a * np.exp(2j * np.pi * grid.frequencies_hz * delay)
    metric = compare_waveforms(grid, a, b)
    assert metric["delay_s"] == pytest.approx(delay, abs=1e-24)
    assert metric["normalized_distortion"] < 1e-12
    _, delayed = grid.envelope(b, 2 * n)
    # Independent continuous sum, not an FFT round trip.
    ref = (
        0.7j
        * np.exp(2j * np.pi * grid.carrier_hz * delay)
        * (
            np.exp(
                -2j
                * np.pi
                * (t[:, None] - delay)
                * (grid.frequencies_hz - grid.carrier_hz)
            )
            @ a
        )
    )
    np.testing.assert_allclose(delayed, ref, atol=1e-11)


def test_window_leakage_against_direct_real_dft():
    grid = SpectralGrid(np.arange(4, 9) * 1e12)
    dt = 1 / (32e12)
    assert grid.window_leakage(dt, 32) < 1e-13
    n = 19
    t = np.arange(n) * dt
    f = grid.frequencies_hz
    # Independently compute off-diagonal estimates for positive and negative images.
    pos = np.exp(2j * np.pi * (f[:, None, None] - f[None, :, None]) * t).mean(axis=2)
    neg = np.exp(2j * np.pi * (f[:, None, None] + f[None, :, None]) * t).mean(axis=2)
    np.fill_diagonal(pos, 0)
    assert grid.window_leakage(dt, n) == pytest.approx(
        np.max(np.sum(abs(pos) + abs(neg), axis=1))
    )
    with pytest.raises(ValueError, match="Nyquist"):
        grid.window_leakage(1 / (15e12), 32)


def test_power_ratios_floor_and_coherence():
    p = power_metrics(2, 0.5, 0.005)
    assert p["transmission"] == 0.25
    assert p["insertion_loss_db"] == pytest.approx(6.020599913)
    assert p["crosstalk_db"] == pytest.approx(-20)
    assert power_metrics(2, 1, 0)["crosstalk_db"] is None
    assert power_metrics(0, 1, 0.1)["transmission"] is None
    np.testing.assert_allclose(coherent_sum([[1, 1j], [-1, 1j]]), [0, 2j])
    with pytest.raises(ValueError):
        power_metrics(1, -1, 0)


def fixture(pol):
    f0 = C0 / 1.55e-6
    cpw = 24
    c = 3 * cpw
    er = np.r_[np.ones(c), np.full(21, 2.25), np.ones(c)]
    d = 1.55e-6 / cpw
    grid = Grid2D(8 * cpw, len(er), d, d, 1 / (72 * f0))
    solver = Yee2D(grid, pol, guide_permittivity(grid, pol, er))
    f = f0 * (1 + np.arange(-4, 5) / 32)
    return solver, er, f


def rephase(basis, phase):
    # Each eigensolver can choose arbitrary independent unit phase.
    return replace(
        basis,
        modes=tuple(
            replace(
                m, fields=MappingProxyType({k: phase * v for k, v in m.fields.items()})
            )
            for m in basis.modes
        ),
    )


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_actual_odd_mode_superposition_and_gauge_flip(pol):
    solver, er, f = fixture(pol)
    g = solver.grid
    a = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2).astype(complex)
    delay = 1 / (8 * (f[1] - f[0]))
    a *= np.exp(2j * np.pi * f * delay)
    src = GuidedSource(
        solver, er, order=1, frequencies_hz=f, amplitudes=a, start=8, stop=g.nx - 8
    )
    state = src.initial_state()
    x = 24
    monitor = GuidedMonitor(solver, src.bases[4], x)
    for _ in range(32 * 72):
        after = src.step(solver, state)
        monitor.record(state, after)
        state = after
    chan = Channel("odd", "out", pol, 1, x * g.dx)
    result = receive_monitor(chan, monitor, src.bases)
    betas = np.array([b.select(1).beta_rad_m for b in src.bases])
    expected = a * np.exp(1j * betas * (x - src.start) * g.dx)
    np.testing.assert_allclose(
        result.amplitudes_sqrt_w_m, expected, rtol=1e-8, atol=1e-9
    )
    # Same measured fields, independently sign/phase-rotated receiving bases.
    rotated = tuple(
        rephase(b, np.exp(1j * (k * 0.82 + np.pi * (k % 2))))
        for k, b in enumerate(src.bases)
    )
    other = receive_monitor(chan, monitor, rotated)
    np.testing.assert_allclose(
        other.amplitudes_sqrt_w_m, expected, rtol=1e-8, atol=1e-9
    )
    np.testing.assert_allclose(other.envelope(36)[1], result.envelope(36)[1], atol=1e-8)
    assert result.mean_power_w_m == pytest.approx(np.sum(abs(a) ** 2), rel=1e-8)
    # Deembedding only the independently known propagation phase leaves true input delay.
    recovered = result.amplitudes_sqrt_w_m * np.exp(
        -1j * betas * (x - src.start) * g.dx
    )
    undelayed = abs(a)
    m = compare_waveforms(result.grid, undelayed, recovered)
    assert m["delay_s"] == pytest.approx(delay, rel=1e-8)
    assert m["normalized_distortion"] < 1e-8
    print(
        f"{pol} odd mode nine-tone: max complex error {np.max(abs(result.amplitudes_sqrt_w_m - expected)):.8g}, "
        f"gauge-rotated {np.max(abs(other.amplitudes_sqrt_w_m - expected)):.8g}, "
        f"true delay {delay:.12g}s measured {m['delay_s']:.12g}s, "
        f"distortion {m['normalized_distortion']:.8g}, window leakage {result.window_leakage_bound:.8g}"
    )

    with pytest.raises(ValueError, match="reference plane"):
        receive_monitor(replace(chan, reference_x_m=(x + 1) * g.dx), monitor, rotated)


def test_ambiguous_mode_rejected_and_no_missing_bins():
    solver, er, f = fixture("TM_z")
    bases = tuple(discrete_guide_basis(solver.grid, "TM_z", er, v) for v in f)
    target = bases[0].select(1)
    competitor = bases[0].select(0)
    # Deliberately provide two identical electric profiles under different IDs.
    bad = replace(bases[0], modes=(replace(competitor, fields=target.fields), target))
    with pytest.raises(ValueError, match="ambiguous"):
        guided_phase_gauge((bad, *bases[1:]), 1)
    grid = SpectralGrid(f)
    a = np.ones(len(f), complex)
    b = a.copy()
    b[3] = 0
    with pytest.raises(ValueError, match="contiguous"):
        compare_waveforms(grid, a, b)
    with pytest.raises(ValueError, match="uniform"):
        SpectralGrid([1, 2, 4])


def test_synthetic_decomposition_sign_flip_zero_and_known_shift():
    solver, er, f = fixture("TM_z")
    bases = tuple(discrete_guide_basis(solver.grid, "TM_z", er, v) for v in f)
    q = guided_phase_gauge(bases, 1)
    rotated = tuple(rephase(b, (-1) ** k) for k, b in enumerate(bases))
    chan = Channel("pulse", "out", "TM_z", 1, 0)
    for delay in [0, 1 / (4 * (f[1] - f[0]))]:
        canonical = np.exp(2j * np.pi * f * delay)
        results = []
        for k, (b, r) in enumerate(zip(bases, rotated)):
            m = b.select(1)
            c = np.cos(m.beta_rad_m * b.grid.dx / 2) * np.cos(
                np.pi * m.frequency_hz * b.grid.dt
            )
            results.append(
                decompose_guided(
                    r,
                    canonical[k] * q[k] * m.electric,
                    canonical[k] * q[k] * m.magnetic * c,
                )
            )
        rx = receive_modal_band(
            chan, rotated, results, window_start_s=0, window_steps=32 * 72
        )
        np.testing.assert_allclose(rx.amplitudes_sqrt_w_m, canonical, atol=1e-12)
        assert compare_waveforms(rx.grid, np.ones(len(f)), rx.amplitudes_sqrt_w_m)[
            "delay_s"
        ] == pytest.approx(delay, abs=1e-24)
        with pytest.raises(ValueError, match="leakage"):
            receive_modal_band(
                chan, rotated, results, window_start_s=0, window_steps=111
            )


def test_transfer_usable_window_and_incoherent_power():
    from footonics.receiver import ReceivedBand

    grid = SpectralGrid(np.arange(4, 9) * 1e12)
    channel = Channel("a", "in", "TM_z", 0, 0)
    q = np.ones(5, complex)
    dt = 1 / 32e12
    leak = grid.window_leakage(dt, 32)
    a = ReceivedBand(channel, grid, [1, 1e-8, 2j, 0, 1], q, 0, dt, 32, leak)
    b = replace(
        a,
        channel=replace(channel, port="out", reference_x_m=1),
        amplitudes_sqrt_w_m=0.5j * a.amplitudes_sqrt_w_m,
    )
    t = calibrated_band_transfer(a, b)
    np.testing.assert_array_equal(t.usable, [True, False, True, False, True])
    np.testing.assert_allclose(t.amplitude[t.usable], 0.5j)
    np.testing.assert_allclose(t.power_ratio[t.usable], 0.25)
    assert np.isnan(t.power_ratio[~t.usable]).all()
    with pytest.raises(ValueError, match="window"):
        calibrated_band_transfer(a, replace(b, window_start_s=dt))
    np.testing.assert_allclose(incoherent_power([[1, 1j], [-1, 1j]]), [2, 2])


def test_eight_bin_sign_flip_false_delay_control():
    grid = SpectralGrid(np.arange(10, 18) * 1e12)
    a = np.ones(8, complex)
    _, original = grid.envelope(a)
    _, flipped = grid.envelope(a * (-1) ** np.arange(8))
    assert np.argmax(abs(original)) == 0
    assert np.argmax(abs(flipped)) == 4
    assert np.mean(abs(original) ** 2) == pytest.approx(np.mean(abs(flipped) ** 2))


def test_waveform_fits_only_usable_bins_but_reports_coverage():
    grid = SpectralGrid(np.arange(10, 15) * 1e12)
    a = np.asarray([100, 1, 1, 1, 0])
    b = np.asarray([0, 1, 1, 1, 0])
    m = compare_waveforms(grid, a, b)
    assert m["usable_bins"] == (1, 2, 3)
    assert m["complex_gain"] == pytest.approx(1)
    assert m["normalized_distortion"] < 1e-12
    assert m["launch_usable_power_fraction"] == pytest.approx(3 / 10003)
    assert m["received_usable_power_fraction"] == pytest.approx(1)
    # A substantial actual amplitude distortion inside the usable band remains visible.
    m = compare_waveforms(grid, a, [0, 1, 2, 1, 0])
    assert m["normalized_distortion"] > 0.2


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_recorded_band_rejects_inconsistent_observation_window(pol):
    solver, er, f = fixture(pol)
    g = solver.grid
    a = np.ones(len(f), complex)
    src = GuidedSource(
        solver, er, order=0, frequencies_hz=f, amplitudes=a, start=8, stop=g.nx - 8
    )
    state = src.initial_state()
    x = 24
    short = GuidedMonitor(solver, src.bases[4], x)
    full = GuidedMonitor(solver, src.bases[4], x)
    count = 32 * 72
    start = 7
    for k in range(start + count):
        after = src.step(solver, state)
        if k >= start:
            full.record(state, after)
            if k < start + 19:
                short.record(state, after)
        state = after
    channel = Channel("test", "out", pol, 0, x * g.dx)
    spectra = tuple(full.spectrum(b) for b in src.bases)
    short_spectra = tuple(short.spectrum(b) for b in src.bases)
    assert short_spectra[0].window.sample_count == 19
    assert spectra[0].window.start_step == start
    assert SpectralGrid(f).window_leakage(g.dt, 19) > 1
    assert SpectralGrid(f).window_leakage(g.dt, count) < 1e-12
    with pytest.raises(ValueError, match="leakage"):
        receive_monitor(channel, short, src.bases)

    def receive(spec, *, t=float(full.times_s[0]), steps=count):
        return receive_modal_band(
            channel, src.bases, spec, window_start_s=t, window_steps=steps
        )

    expected = a * np.exp(
        1j * np.array([b.select(0).beta_rad_m for b in src.bases]) * (x - src.start) * g.dx
    )
    np.testing.assert_allclose(receive(spectra).amplitudes_sqrt_w_m, expected, atol=1e-8)
    # Externally generated phasors still use an explicit caller-supplied window.
    external = tuple(replace(s, window=None) for s in spectra)
    np.testing.assert_allclose(receive(external).amplitudes_sqrt_w_m, expected, atol=1e-8)
    with pytest.raises(ValueError, match="recorded observation window"):
        receive(short_spectra)
    with pytest.raises(ValueError, match="recorded observation window"):
        receive(spectra, t=float(full.times_s[0] + g.dt))
    with pytest.raises(ValueError, match="recorded observation window"):
        receive(spectra, steps=2 * count)
    for bad_window in (
        None,
        replace(spectra[0].window, start_step=start + 1),
        replace(spectra[0].window, sample_count=count - 1),
        replace(spectra[0].window, dt_s=2 * g.dt),
    ):
        bad = (replace(spectra[0], window=bad_window), *spectra[1:])
        with pytest.raises(ValueError, match="recorded observation window"):
            receive(bad)


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_recorded_band_rejects_mixed_or_mislabeled_reference_planes(pol):
    solver, er, f = fixture(pol)
    g = solver.grid
    a = np.ones(len(f), complex)
    src = GuidedSource(
        solver, er, order=0, frequencies_hz=f, amplitudes=a, start=8, stop=g.nx - 8
    )
    state = src.initial_state()
    x, y = 24, 48
    near = GuidedMonitor(solver, src.bases[4], x)
    far = GuidedMonitor(solver, src.bases[4], y)
    count = 32 * 72
    for _ in range(count):
        after = src.step(solver, state)
        near.record(state, after)
        far.record(state, after)
        state = after

    channel = Channel("test", "out", pol, 0, x * g.dx)
    other = replace(channel, reference_x_m=y * g.dx)
    near_spectra = tuple(near.spectrum(b) for b in src.bases)
    far_spectra = tuple(far.spectrum(b) for b in src.bases)
    assert near_spectra[0].window == far_spectra[0].window

    def receive(spec, ch=channel):
        return receive_modal_band(
            ch, src.bases, spec, window_start_s=0.0, window_steps=count
        )

    # Both actual planes are independently qualified against the known
    # discrete wave propagation. Cross-plane comparison is still allowed.
    beta = np.array([b.select(0).beta_rad_m for b in src.bases])
    for ch, spectra, monitor, index in (
        (channel, near_spectra, near, x),
        (other, far_spectra, far, y),
    ):
        expected = a * np.exp(1j * beta * (index - src.start) * g.dx)
        np.testing.assert_allclose(
            receive(spectra, ch).amplitudes_sqrt_w_m, expected, atol=1e-8
        )
        np.testing.assert_allclose(
            receive_monitor(ch, monitor, src.bases).amplitudes_sqrt_w_m, expected, atol=1e-8
        )
    transfer = calibrated_band_transfer(
        receive(near_spectra), receive(far_spectra, other)
    )
    np.testing.assert_allclose(
        transfer.amplitude, np.exp(1j * beta * (y - x) * g.dx), atol=1e-8
    )
    for bad in (
        far_spectra,
        near_spectra[:4] + far_spectra[4:],
        (replace(near_spectra[0], reference_x_m=None), *near_spectra[1:]),
    ):
        with pytest.raises(ValueError, match="reference plane"):
            receive(bad)

    # External phasors explicitly rely on caller-provided provenance.
    external = tuple(
        replace(s, window=None, reference_x_m=None) for s in near_spectra
    )
    np.testing.assert_allclose(
        receive(external).amplitudes_sqrt_w_m,
        receive(near_spectra).amplitudes_sqrt_w_m,
    )
