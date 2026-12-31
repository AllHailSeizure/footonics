"""Regression of scheduled pulses traversing one real zero-start Yee guide."""

import json
import math

import numpy as np
import pytest

from footonics.fdtd import C0
from footonics.receiver import SpectralGrid
from footonics.reference.slab import slab_modes
from footonics.tdm import (
    TDMConfig,
    _acceptance,
    _case,
    _continuum_reference,
    _moments,
    _raw_flux_stats,
    _slot_delay,
    json_ready,
    run_tdm,
)


@pytest.fixture(scope="module", params=["TM_z", "TE_z"])
def physical(tmp_path_factory, request):
    # Exercise the default public JSON-safe report, then recover numerical
    # arrays for independent calculations below.
    path = tmp_path_factory.mktemp("tdm-report") / "report.json"
    path.write_text(
        json.dumps(run_tdm(TDMConfig(polarization=request.param)), allow_nan=False),
        encoding="utf-8",
    )
    report = json.loads(path.read_text(encoding="utf-8"))

    def decode(value):
        if isinstance(value, dict):
            if value.keys() == {"real", "imag"}:
                return np.array(value["real"]) + 1j * np.array(value["imag"])
            return {k: decode(v) for k, v in value.items()}
        if isinstance(value, list):
            if value and all(isinstance(v, (int, float, bool)) for v in value):
                return np.array(value)
            return [decode(v) for v in value]
        return value

    return decode(report)


def test_separated_and_reduced_guard(physical):
    a = physical["acceptance"]
    assert a["passed"], a
    assert a["gates"]["isolated_energy_conservation"]
    isolated_errors = [
        abs(d["energy_output_input_ratio"] - 1)
        for case in physical["cases"].values()
        for d in case["isolated_delay"]
    ]
    assert a["max_isolated_energy_relative_error"] == max(isolated_errors)
    assert max(isolated_errors) <= 0.02
    separated = physical["cases"]["separated"]
    compressed = physical["cases"]["compressed"]
    np.testing.assert_allclose(
        separated["output_slot_energy_ratio"], 1, atol=0.02, rtol=0
    )
    assert max(separated["isolated_adjacent_leakage_db"]) <= -20
    assert max(compressed["isolated_adjacent_leakage_db"]) > -20
    assert 0 < compressed["guard_interval_s"] < separated["guard_interval_s"]
    # Independent infinite-band Gaussian tail control (finite band/mesh and
    # gate sampling may differ). Power I(t)=exp[-(2*pi*sigma*t)^2].
    f = physical["physical"]["carrier_hz"]
    sigma = physical["physical"]["tone_amplitude_sigma_hz"]
    for sep, case in ((32, separated), (12, compressed)):
        tail = 0.5 * math.erfc(math.pi * sigma * sep / f)
        ref = tail / (1 - tail)
        np.testing.assert_allclose(
            case["continuum_adjacent_leakage_ratio"], ref, rtol=0.06
        )
        # Same ordering and order of magnitude in actual optical propagation.
        np.testing.assert_allclose(
            case["isolated_adjacent_leakage_ratio"], ref, rtol=0.25
        )


def test_actual_field_waveform_calibration_and_reference(physical):
    p = physical["physical"]
    f = p["frequencies_hz"]
    t = physical["actual_runs"]["a"][1]["envelope_times_s"]
    dt_env = p["period_s"] / len(t)
    for name, ports in physical["actual_runs"].items():
        for port in ports:
            assert port["window_steps"] == p["observation_steps"]
            assert port["window_start_s"] == 0
            assert port["window_leakage_bound"] < 1e-3
            assert (
                len(port["raw_times_s"])
                == len(port["raw_electric_v_m"])
                == p["observation_steps"]
            )
            assert port["raw_electric_v_m"][0] == 0
            assert np.max(abs(port["raw_electric_v_m"])) > 0
            assert np.max(abs(port["raw_signed_flux_w_m"])) > 0
            assert port["raw_vs_modal_relative_error"] < 0.02
            np.testing.assert_allclose(
                port["raw_forward_coefficients_sqrt_w_m"],
                port["modal_coefficients_sqrt_w_m"] * port["modal_phase_gauge"],
                atol=1e-12,
            )
            # Direct complex synthesis and integrated Parseval, independent
            # of the FFT reconstruction used by the receiver.
            ref = (
                np.exp(-2j * np.pi * t[:, None] * (f - p["carrier_hz"]))
                @ port["modal_coefficients_sqrt_w_m"]
            )
            np.testing.assert_allclose(port["envelope_sqrt_w_m"], ref, atol=1e-12)
            assert np.sum(abs(ref) ** 2) * dt_env == pytest.approx(
                port["period_energy_j_m"], rel=1e-12
            )
            if name.endswith("combined"):
                isolated_b = physical["actual_runs"][name.replace("combined", "b")]
                idx = 0 if port is ports[0] else 1
                combined = (
                    physical["actual_runs"]["a"][idx]["modal_coefficients_sqrt_w_m"]
                    + isolated_b[idx]["modal_coefficients_sqrt_w_m"]
                )
                np.testing.assert_allclose(
                    port["modal_coefficients_sqrt_w_m"], combined, atol=1e-12
                )
    for name, case in physical["cases"].items():
        for d in case["isolated_delay"]:
            assert d["modal_relative_error"] <= 0.02
            assert d["raw_relative_error"] <= 0.02
            assert d["phase_relative_error"] <= 0.02
            assert d["phase_launch_usable_power_fraction"] >= 0.99
            assert d["phase_received_usable_power_fraction"] >= 0.99
            assert d["output_rms_duration_s"] > 0
            assert d["continuum_output_rms_duration_s"] > 0
            assert d["energy_output_input_ratio"] == pytest.approx(1, rel=0.02)
        cut = case["gate_midpoint_s"][1]
        combined = physical["actual_runs"][name + "_combined"][1]["envelope_sqrt_w_m"]
        early = t < cut
        independently_gated = (
            np.array(
                [np.sum(abs(combined[early]) ** 2), np.sum(abs(combined[~early]) ** 2)]
            )
            * dt_env
        )
        np.testing.assert_allclose(
            case["actual_combined_output_slot_energy_j_m"],
            independently_gated,
            rtol=1e-12,
        )
    # Coherent cross term is measured, not forcefully zeroed when slots overlap.
    comp = physical["cases"]["compressed"]
    assert np.max(abs(comp["coherent_cross_term_j_m"])) > 0.01 * np.min(
        comp["isolated_launch_energy_j_m"]
    )
    assert json_ready(
        physical["physical"]["canonical_launch_slot_a_sqrt_w_m"]
    ).keys() == {"real", "imag"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cells_per_wavelength": 15},
        {"cells_per_wavelength": True},
        {"polarization": "3D"},
        {"wavelength_m": float("nan")},
    ],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        TDMConfig(**kwargs)


def test_full_report_serializes_without_nonfinite_values(physical):
    report = json_ready(physical)
    encoded = json.dumps(report, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["acceptance"]["passed"]
    assert decoded["physical"]["grid"]["boundary"] == "periodic"
    assert decoded["provenance"]["source_sha256"]["tdm.py"]
    assert (
        len(decoded["actual_runs"]["a"][0]["modal_coefficients_sqrt_w_m"]["real"]) == 31
    )


def test_nonfinite_report_not_serialized():
    with pytest.raises(ValueError, match="nonfinite"):
        json_ready({"bad": np.array([np.inf])})
    with pytest.raises(ValueError, match="nonfinite"):
        json_ready(float("nan"))


@pytest.mark.parametrize("polarization", ["TM_z", "TE_z"])
def test_isolated_compressed_energy_loss_fails_acceptance(polarization):
    """Manufactured calibrated spectra, not a claim of physical solver loss."""
    wavelength = 1.55e-6
    f = C0 / wavelength
    grid = SpectralGrid(f * (1 + np.arange(-15, 16) / 96))
    weights = np.exp(-0.5 * ((grid.frequencies_hz - f) / (0.025 * f)) ** 2)
    weights /= weights.sum()
    width = 0.375 * wavelength

    def continuum_beta(freq):
        return slab_modes(1.0, 1.5, 1.0, width, freq, polarization)[0].beta_rad_m

    beta = np.array([continuum_beta(fi) for fi in grid.frequencies_hz])
    distance = wavelength * np.array([1.0, 5.0])
    df = f * 1e-4
    gate_delay = distance * (
        continuum_beta(f + df) - continuum_beta(f - df)
    ) / (4 * np.pi * df)

    def coeff(center, amplitude):
        return amplitude * weights * np.exp(2j * np.pi * grid.frequencies_hz * center / f)

    def port(amplitudes):
        t, envelope = grid.envelope(amplitudes, 3072)
        power = abs(envelope) ** 2
        dt = grid.period_s / len(t)
        # Ideal synthetic directional measurement and calibrated raw flux.
        return {
            "envelope_times_s": t,
            "envelope_power_w_m": power,
            "modal_coefficients_sqrt_w_m": amplitudes,
            "moments": _moments(t, power, dt),
            "raw_moments": _raw_flux_stats(t, power, dt),
            "period_energy_j_m": float(np.sum(abs(amplitudes) ** 2) * grid.period_s),
            "raw_vs_modal_relative_error": 0.0,
            "window_leakage_bound": 0.0,
            "other_guided_energy_j_m": 0.0,
            "backward_mode_energy_j_m": 0.0,
        }

    def run(a, output_gain=1.0):
        return [
            port(a * np.exp(1j * beta * d) * (1 if j == 0 else output_gain))
            for j, d in enumerate(distance)
        ]

    def reference(a):
        return [_continuum_reference(grid, a, beta, d) for d in distance]

    a = coeff(24, 1)
    run_a = run(a)
    ref_a = reference(a)

    def cases_and_measurements(compressed_b_gain):
        cases = {}
        measurements = {"a": run_a}
        for name, separation in (("separated", 32), ("compressed", 12)):
            b = coeff(24 + separation, 0.75 * np.exp(0.6j))
            run_b = run(b, compressed_b_gain if name == "compressed" else 1.0)
            combined = [
                port(
                    pa["modal_coefficients_sqrt_w_m"] + pb["modal_coefficients_sqrt_w_m"]
                )
                for pa, pb in zip(run_a, run_b)
            ]
            cases[name] = _case(
                separation,
                [run_a, run_b, combined],
                [ref_a, reference(b)],
                grid,
                [a, b],
                gate_delay,
            )
            measurements[name + "_b"] = run_b
            measurements[name + "_combined"] = combined
        return cases, measurements

    clean_cases, clean_measurements = cases_and_measurements(1.0)
    clean = _acceptance(clean_cases, clean_measurements)
    assert clean["passed"], clean
    assert clean["max_isolated_energy_relative_error"] < 1e-12
    # Overlap physically gives nonunity combined gate ratios, even when lossless.
    assert np.max(abs(clean_cases["compressed"]["output_slot_energy_ratio"] - 1)) > 0.02

    fault_cases, fault_measurements = cases_and_measurements(0.5)
    fault = _acceptance(fault_cases, fault_measurements)
    assert not fault["passed"]
    assert fault["max_isolated_energy_relative_error"] == pytest.approx(0.75)
    assert not fault["gates"]["isolated_energy_conservation"]
    assert all(
        passed
        for name, passed in fault["gates"].items()
        if name != "isolated_energy_conservation"
    )
    assert fault_cases["compressed"]["isolated_delay"][1][
        "energy_output_input_ratio"
    ] == pytest.approx(0.25)

    for port_index in (0, 1):
        for invalid in (0.0, -1.0, float("nan"), float("inf")):
            broken = [dict(p) for p in run_a]
            broken[port_index]["period_energy_j_m"] = invalid
            with pytest.raises(
                ValueError, match="positive finite isolated modal energies"
            ):
                _slot_delay(broken, ref_a, grid)
