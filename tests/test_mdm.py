"""MDM physical known-answer tests (no invented scattering matrix)."""

import numpy as np
import pytest

from footonics.mdm import (
    MdmConfig,
    _reduce_straight_measurements,
    _straight_spectral_fidelity,
    asymmetric_mdm,
    mdm_report,
    straight_mdm,
)
from footonics.reference.slab import slab_modes
from footonics.receiver import SpectralGrid


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_physical_straight_mdm(pol):
    result = straight_mdm(MdmConfig(polarization=pol))
    assert result.passed
    # Independent modal launches should not masquerade coherent
    # intended channel #2 power as undesired channel #1 power.
    assert result.straight_unwanted_fraction < 0.01
    assert result.desired_energy_error < 0.02
    assert result.superposition_error < 0.02
    assert result.backward_fraction < 0.01
    assert (
        np.max(
            abs(result.measured_simultaneous - result.measured_independent.sum(axis=0))
        )
        < 1e-8
    )
    # Dispersion can reverse the relative group velocity: the independent
    # slab reference predicts positive TM_z but negative TE_z differential.
    sign = 1 if pol == "TM_z" else -1
    assert sign * result.differential_delay_s > 0
    assert sign * result.continuum_differential_delay_s > 0
    # Coherent distinct envelopes at both receiving modal coordinates:
    # recover line energies and independently check sampled time Parseval.
    grid = SpectralGrid(result.frequencies_hz)
    envelopes = []
    for j in (0, 1):
        _, wave = grid.envelope(result.measured_simultaneous[-1, j], 36)
        envelopes.append(wave)
        assert np.mean(abs(wave) ** 2) == pytest.approx(
            np.sum(abs(result.source_coefficients[j]) ** 2), rel=0.02
        )
    assert not np.allclose(envelopes[0], envelopes[1])
    assert result.beat_probe_error < 0.02
    assert result.independent_spectral_fidelity.passed
    assert result.simultaneous_spectral_fidelity.passed
    np.testing.assert_array_equal(result.phase_fit_usable_count, [9, 9])
    np.testing.assert_allclose(result.phase_launch_usable_power_fraction, 1)
    np.testing.assert_allclose(result.phase_received_usable_power_fraction, 1)
    # Retain measured extrema as CI evidence, not only a pass bit.
    print(
        "spectral fidelity",
        pol,
        result.independent_spectral_fidelity,
        result.simultaneous_spectral_fidelity,
        "phase distortion",
        result.phase_distortion,
    )
    print(
        pol,
        "unwanted",
        result.straight_unwanted_fraction,
        "delay(fs)",
        result.group_delay_s * 1e15,
        "continuum(fs)",
        result.continuum_delay_s * 1e15,
        "differential(fs)",
        result.differential_delay_s * 1e15,
        "beat um",
        result.beat_length_m * 1e6,
    )


def test_physical_asymmetric_mdm():
    config = MdmConfig()
    g, er, cells, p = config.device_geometry()
    # A shifted actual dielectric section, with identical modal ports.
    assert np.array_equal(cells[p["left_plane"]], er)
    assert np.array_equal(cells[p["right_plane"]], er)
    assert np.array_equal(
        cells[g.nx // 2], np.roll(er, config.cells_per_wavelength // 8)
    )
    x = asymmetric_mdm(config)
    assert x.passed
    assert x.modal_orders == (("left", 0), ("left", 1), ("right", 0), ("right", 1))
    assert x.cross_power >= 1e-3
    np.testing.assert_allclose(x.s, x.s.T, atol=0.02, rtol=0)
    assert x.max_raw_balance_error <= 0.02
    assert x.max_corrected_balance_error <= 0.02
    # The lateral and signed x nonmodal terms remain independent.
    assert max(x.lateral_raw_fraction) > 1e-5
    assert max(abs(x.signed_x_residual_fraction)) > max(x.lateral_raw_fraction)
    assert abs(x.simultaneous_incident[0]) > 1e-3
    assert abs(x.simultaneous_incident[1]) > 1e-3
    assert x.simultaneous_complex_error < 0.02
    print(
        "cross",
        x.cross_power,
        "reciprocity",
        x.reciprocity_error,
        "contour",
        x.max_raw_balance_error,
        "guided plus contour",
        x.max_corrected_balance_error,
        "simultaneous complex error",
        x.simultaneous_complex_error,
        "simultaneous raw/corrected error and field residual",
        x.simultaneous_raw_balance_error,
        x.simultaneous_corrected_balance_error,
        x.simultaneous_field_residual,
        "lateral",
        x.lateral_raw_fraction,
        "signed residual",
        x.signed_x_residual_fraction,
    )


@pytest.mark.parametrize(
    "kw",
    [
        {"cells_per_wavelength": 15},
        {"cells_per_wavelength": 20},
        {"wavelength_m": 0},
        {"wavelength_m": True},
        {"polarization": "PDM"},
        {"extra_cladding_wavelengths": -1},
    ],
)
def test_invalid_mdm_config(kw):
    with pytest.raises(ValueError):
        MdmConfig(**kw)


def _synthetic_straight_observation(pol, *, swap_plane=None, gain=1.0):
    """Manufactured known answer for the actual measurement reducer, no FDTD.

    Use independent continuum slab roots as the exact fixture propagation
    constants. In the physical experiment the corresponding constants are
    the discrete Yee eigenvalues and the continuum values remain separate.
    """
    from footonics.fdtd import C0

    lam = 1.55e-6
    f0 = C0 / lam
    k = np.arange(-4, 5)
    freqs = f0 * (1 + k / 64)
    grid = SpectralGrid(freqs)
    source = np.stack(
        [
            np.exp(-0.5 * (k / 1.5) ** 2),
            0.75j * np.exp(-0.5 * ((k - 0.5) / 1.7) ** 2) * np.exp(2j * np.pi * k / 8),
        ]
    )
    modes = [slab_modes(1.0, 1.5, 1.0, 0.75 * lam, f, pol) for f in freqs]
    betas = np.array([[m[j].beta_rad_m for m in modes] for j in (0, 1)])
    planes = np.arange(1, 7) * lam
    expected = np.empty((len(planes), 2, len(freqs)), complex)
    # Direct known-number complex phasor construction, not the fidelity helper.
    for i, x in enumerate(planes):
        for j in (0, 1):
            for q in range(len(freqs)):
                phase = betas[j, q] * (x - lam / 12)
                expected[i, j, q] = source[j, q] * complex(
                    np.cos(phase), np.sin(phase)
                )
    sim = gain * expected
    if swap_plane is not None:
        # A stationary linear lossless straight guide cannot transfer power
        # between two different optical frequencies this way. Preserve their
        # total power and measured phase, and keep the center tone untouched.
        ix = [0, 3]
        tones = sim[swap_plane, 0, ix].copy()
        sim[swap_plane, 0, ix] = abs(tones[::-1]) * tones / abs(tones)
    independent = np.zeros((2, *sim.shape), complex)
    for j in (0, 1):
        independent[j, :, j] = sim[:, j]
    center = len(freqs) // 2
    profile = [modes[center][j].profile([0.45 * lam])[0] for j in (0, 1)]
    reference_probe = np.sum(expected[:, :, center] * profile, axis=1)
    probe = gain * reference_probe
    return _reduce_straight_measurements(
        grid,
        source,
        planes,
        expected[0],
        betas,
        betas,
        sim,
        independent,
        np.zeros_like(sim),
        np.zeros_like(independent),
        probe,
        reference_probe,
    )


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
@pytest.mark.parametrize("plane", [2, -1])
def test_mdm_all_tone_fidelity_rejects_energy_preserving_redistribution(pol, plane):
    valid = _synthetic_straight_observation(pol)
    assert valid.passed
    assert (
        valid.independent_spectral_fidelity.max_propagation_complex_relative_error
        < 1e-12
    )
    fault = _synthetic_straight_observation(pol, swap_plane=plane)
    # Confirm all old, aggregate/center-frequency gates still pass.
    assert fault.desired_energy_error < 1e-12
    assert fault.superposition_error < 1e-12
    assert fault.backward_fraction == 0
    assert fault.straight_unwanted_fraction == 0
    assert fault.beat_probe_error < 1e-12
    assert abs(fault.beat_length_m / fault.continuum_beat_length_m - 1) < 1e-12
    np.testing.assert_allclose(fault.group_delay_s, fault.continuum_delay_s, rtol=1e-12)
    assert fault.independent_spectral_fidelity.max_propagation_complex_relative_error > 20
    assert fault.simultaneous_spectral_fidelity.max_propagation_power_relative_error > 700
    assert not fault.independent_spectral_fidelity.passed
    assert not fault.simultaneous_spectral_fidelity.passed
    assert not fault.passed


def test_spectral_fidelity_cannot_drop_a_weak_or_invalid_tone():
    scheduled = np.array([[1, 0.5, 0.2], [0.9j, 0.4, 0.3]], complex)
    betas = np.array([[1, 2, 3], [2, 3, 4]])
    planes = np.array([0.0, 1.0, 2.0])
    valid = scheduled[None] * np.exp(1j * planes[:, None, None] * betas[None])
    assert _straight_spectral_fidelity(scheduled, betas, planes, valid).passed
    weak = valid.copy()
    weak[0, 0, 2] = 1e-5
    with pytest.raises(ValueError, match="floor"):
        _straight_spectral_fidelity(scheduled, betas, planes, weak)
    missing = valid.copy()
    missing[-1, 0, 2] = 0
    assert not _straight_spectral_fidelity(scheduled, betas, planes, missing).passed
    invalid = valid.copy()
    invalid[-1, 1, 2] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        _straight_spectral_fidelity(scheduled, betas, planes, invalid)
    # Wrong launch power with otherwise exact propagation must be rejected.
    assert not _straight_spectral_fidelity(scheduled, betas, planes, 0.95 * valid).passed


def test_mdm_report_denominator_is_measured_independent_input(monkeypatch):
    # Uniform 0.5% amplitude launch deviation within the acceptance thresholds,
    # but no actual guide loss. Nominal launch would incorrectly report loss.
    result = _synthetic_straight_observation("TM_z", gain=0.995)
    assert result.passed
    monkeypatch.setattr("footonics.mdm.straight_mdm", lambda _: result)
    report = mdm_report(MdmConfig(), straight_only=True)
    for j, channel in enumerate(report["straight"]["channels"]):
        nominal = np.sum(abs(result.source_coefficients[j]) ** 2)
        measured = np.sum(abs(result.measured_independent[j, 0, j]) ** 2)
        assert channel["scheduled_launch_mean_power_w_m"] == pytest.approx(nominal)
        assert channel["launch_mean_power_w_m"] == pytest.approx(measured)
        assert measured / nominal == pytest.approx(0.995**2)
        assert channel["metrics"]["transmission"] == pytest.approx(1)
        assert channel["metrics"]["insertion_loss_db"] == pytest.approx(0)
