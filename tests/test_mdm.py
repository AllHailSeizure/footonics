"""MDM physical known-answer tests (no invented scattering matrix)."""

import numpy as np
import pytest

from footonics.mdm import MdmConfig, asymmetric_mdm, straight_mdm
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
