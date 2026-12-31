"""Installed-package reproducible guide lab and independent delay controls."""

import json
import subprocess
import sys

import numpy as np
import pytest

from footonics.waveguide_lab import LabConfig, coupled_lab, run_lab


def _verify(report, pol):
    assert report["schema"] == "footonics.guide-lab.v1"
    assert report["passed"]
    assert report["provenance"]["package_version"]
    assert all(len(h) == 64 for h in report["provenance"]["source_sha256"].values())
    st = report["straight"]
    mon = st["monitor"]
    assert st["config"]["polarization"] == pol
    assert len(mon["time_s"]) == mon["samples"]
    t = np.array(mon["time_s"])
    a = np.array(mon["raw_signed_power_a_w_m"])
    b = np.array(mon["raw_signed_power_b_w_m"])
    assert np.isfinite(a).all() and np.isfinite(b).all()
    # Independent calculation from exported actual time-domain flux; this
    # does not use the numerically projected phase spectrum or delay record.
    raw = float(np.dot(t, b) / sum(b) - np.dot(t, a) / sum(a))
    measured = st["group_delay"]
    assert raw == pytest.approx(measured["pulse_raw_centroid_s"], rel=1e-12)
    assert measured["modal_phase_slope_s"] == pytest.approx(raw, rel=0.02)
    assert measured["discrete_beta_difference_s"] == pytest.approx(raw, rel=0.02)
    assert measured["phase_relative_error"] <= 0.02
    assert measured["raw_relative_error"] <= 0.02
    assert len(st["modes"]) >= 1
    for mode in st["modes"]:
        assert mode["residual"] <= 1e-10
        for arr in mode["fields"].values():
            assert len(arr["real"]) == len(arr["imag"]) == st["grid"]["ny"]
    _verify_coupled(report["coupled"])
    assert "not" in mon["absolute_modal_gauge"]
    assert st["field_units"]["modal_power"] == "W/m"


def _verify_coupled(coupled):
    samples = coupled["samples"]
    x = np.array([row["distance_m"] for row in samples])
    assert np.diff(x) == pytest.approx(coupled["grid"]["dx_m"])
    def phasors(mode):
        return np.array([complex(row[mode]["real"], row[mode]["imag"]) for row in samples])

    phase = np.unwrap(np.angle(phasors("even") / phasors("odd")))
    independent = np.pi / np.polyfit(x, phase, 1)[0]
    assert coupled["phase_measurement"]["status"] == "resolved"
    assert coupled["measured_length_m"] == pytest.approx(independent, rel=1e-12)
    assert coupled["relative_length_error"] <= 0.05
    assert coupled["cross_fraction_max_error"] <= 0.05
    assert coupled["acceptance"]["passed"]


def test_actual_default_coupler():
    _verify_coupled(coupled_lab())


def test_actual_power_centroid_vs_phase_slope():
    result = run_lab(LabConfig(cells_per_wavelength=24, polarization="TM_z", order=0))
    _verify(result, "TM_z")
    # Export is strict JSON, not a Python object or nonfinite sentinel.
    json.dumps(result, allow_nan=False)


def test_installed_cli_outside_checkout(tmp_path):
    out = tmp_path / "guide.json"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "footonics.waveguide_lab",
            "--output",
            str(out),
            "--cpw",
            "32",
            "--polarization",
            "TE_z",
            "--mode-order",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    _verify(json.loads(out.read_text()), "TE_z")


def test_bad_lab_geometry_rejected():
    with pytest.raises(ValueError):
        LabConfig(cells_per_wavelength=31)
    with pytest.raises(ValueError):
        LabConfig(core_width_wavelengths=0.871)


def _manufactured_scan(solver, planes, splitting):
    """Consistent unit-power phasors and bar/cross powers, not a Yee result."""
    from footonics.waveguide_device import CouplerSample

    rows = []
    for i in planes:
        x = (i - planes[0]) * solver.grid.dx
        a, b = np.exp(1j * splitting * x) / np.sqrt(2), 1 / np.sqrt(2)
        rows.append(
            CouplerSample(x, abs(a + b) ** 2 / 2, abs(a - b) ** 2 / 2, 1.0, a, b)
        )
    return tuple(rows)


def test_coupler_wrong_ninefold_winding_fails(monkeypatch):
    from footonics.fdtd import C0
    from footonics.reference.coupled import coupled_supermode_betas

    cfg = LabConfig()
    wl = cfg.wavelength_m
    be, bo = coupled_supermode_betas(1.0, 1.5, 0.375 * wl, 0.125 * wl, C0/wl, "TM_z")
    # Nine turns at the old nine positions aliased the expected single turn.
    wrong_split = 9 * (be - bo)

    def too_fast(solver, epsilon_r, *, planes, **kwargs):
        return _manufactured_scan(solver, planes, wrong_split)

    monkeypatch.setattr("footonics.waveguide_lab.ideal_coupler_scan", too_fast)
    report = coupled_lab(cfg)
    assert report["phase_measurement"]["status"] == "resolved"
    assert report["phase_measurement"]["fitted_split_rad_m"] == pytest.approx(
        wrong_split, rel=1e-12
    )
    assert report["measured_length_m"] == pytest.approx(np.pi / wrong_split, rel=1e-12)
    assert report["relative_length_error"] == pytest.approx(8 / 9)
    assert report["cross_fraction_max_error"] > 0.05
    assert not report["acceptance"]["passed"]


def test_coupler_sparse_capture_returns_unresolved(monkeypatch):
    from footonics.fdtd import C0
    from footonics.reference.coupled import coupled_supermode_betas

    cfg = LabConfig()
    wl = cfg.wavelength_m
    be, bo = coupled_supermode_betas(1.0, 1.5, 0.375 * wl, 0.125 * wl, C0/wl, "TM_z")

    def missing_planes(solver, epsilon_r, *, planes, **kwargs):
        indices = np.rint(np.linspace(0, len(planes) - 1, 9)).astype(int)
        sparse = tuple(planes[i] for i in indices)
        return _manufactured_scan(solver, sparse, be - bo)

    monkeypatch.setattr("footonics.waveguide_lab.ideal_coupler_scan", missing_planes)
    report = coupled_lab(cfg)
    assert report["phase_measurement"]["status"] == "unresolved"
    assert report["measured_length_m"] is None
    assert report["relative_length_error"] is None
    assert not report["acceptance"]["passed"]
    json.dumps(report, allow_nan=False)


def test_coupler_nyquist_increment_is_unresolved(monkeypatch):

    def at_nyquist(solver, epsilon_r, *, planes, **kwargs):
        return _manufactured_scan(solver, planes, np.pi / solver.grid.dx)

    monkeypatch.setattr("footonics.waveguide_lab.ideal_coupler_scan", at_nyquist)
    report = coupled_lab()
    assert report["phase_measurement"]["status"] == "unresolved"
    assert "Nyquist" in report["phase_measurement"]["reason"]
    assert report["measured_length_m"] is None
    assert not report["acceptance"]["passed"]
    json.dumps(report, allow_nan=False)
