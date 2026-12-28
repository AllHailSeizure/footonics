"""Installed-package reproducible guide lab and independent delay controls."""

import json
import subprocess
import sys

import numpy as np
import pytest

from footonics.waveguide_lab import LabConfig, run_lab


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
    assert report["coupled"]["relative_length_error"] <= 0.05
    assert report["coupled"]["cross_fraction_max_error"] <= 0.05
    assert "not" in mon["absolute_modal_gauge"]
    assert st["field_units"]["modal_power"] == "W/m"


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
