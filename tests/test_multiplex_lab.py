"""Independent known-number comparison checks; fixture is not physical evidence."""

import xml.etree.ElementTree as ET
import pytest

from footonics.multiplex_lab import compare_reports, write_svg


def known_reports():
    # Two distinct design lines, not intended to model a physical device.
    def row(channel, desired, leak, frequency):
        metric = {
            "transmission": desired,
            "insertion_loss_db": 1.2,
            "crosstalk_ratio": leak,
            "crosstalk_db": -10.0,
            "unwanted_below_floor": False,
        }
        return {
            "design_channel": channel,
            "frequency_hz": frequency,
            "wavelength_m": 3e8 / frequency,
            channel: metric,
        }

    w = {
        "dual_design_rows": [
            row("drop", 0.91, 0.1, 1e14),
            row("bar", 0.82, 0.08, 2e14),
        ],
        "sampled_passbands": {"drop": {"passing_sample_span_hz": [1e14, 1.1e14]}},
        "passed": True,
        "frequencies_hz": [1e14, 2e14],
        "rows": [
            {"transmitted_power": [0.09, 0.91]},
            {"transmitted_power": [0.82, 0.08]},
        ],
    }
    sep = {
        "slot_ids": ["a", "b"],
        "guard_interval_s": 1.2e-13,
        "isolated_launch_energy_j_m": [2e-14, 1e-14],
        "actual_combined_output_slot_energy_j_m": [1.96e-14, 1.01e-14],
        "output_slot_energy_ratio": [0.98, 1.01],
        "isolated_adjacent_leakage_ratio": [0.001, 0.002],
        "isolated_adjacent_leakage_db": [-30, -27],
        "isolated_delay": [
            {"modal_centroid_s": 4e-14, "continuum_centroid_s": 3.99e-14},
            {"modal_centroid_s": 4.1e-14, "continuum_centroid_s": 4.09e-14},
        ],
    }
    comp = {
        "guard_interval_s": 5e-15,
        "output_slot_energy_ratio": [1.2, 1.5],
        "isolated_adjacent_leakage_db": [-8, -9],
    }
    t = {
        "schema": "footonics.tdm.v1",
        "cases": {"separated": sep, "compressed": comp},
        "acceptance": {"passed": True},
        "actual_runs": {
            "separated_combined": [
                {},
                {
                    "envelope_times_s": [0, 1e-14, 2e-14],
                    "envelope_power_w_m": [0, 1, 0],
                },
            ],
            "compressed_combined": [
                {},
                {
                    "envelope_times_s": [0, 1e-14, 2e-14],
                    "envelope_power_w_m": [0.1, 1.5, 0.1],
                },
            ],
        },
    }

    def mdm_channel(j):
        return {
            "mode_order": j,
            "launch_mean_power_w_m": 2,
            "received_independent_mean_power_w_m": 2,
            "received_simultaneous_mean_power_w_m": 1.99,
            "group_delay_s": 4e-14 + j * 2e-15,
            "continuum_group_delay_s": 4e-14 + j * 2e-15,
            "metrics": {
                "transmission": 1,
                "insertion_loss_db": 0,
                "crosstalk_ratio": 1e-25,
                "crosstalk_db": None,
                "unwanted_below_floor": True,
            },
        }

    m = {
        "schema": "footonics.mdm.v1",
        "straight": {
            "channels": [mdm_channel(0), mdm_channel(1)],
            "differential_delay_s": 2e-15,
        },
        "asymmetric": {
            "s_power": [
                [0, 0, 0.7, 0.3],
                [0, 0, 0.3, 0.7],
                [0.7, 0.3, 0, 0],
                [0.3, 0.7, 0, 0],
            ]
        },
        "passed": True,
    }
    return w, t, m


def test_method_specific_denominators_and_no_fake_floor():
    w, t, m = known_reports()
    summary = compare_reports(w, t, m)
    assert summary["passed"] and len(summary["channels"]) == 6
    w0, w1, t0, t1, m0, m1 = summary["channels"]
    assert w0["desired_fraction"] == 0.91 and w0["denominator"].endswith("W/m")
    assert w1["frequency_hz"] == 2e14 and w1["delay_s"] is None
    assert t0["desired_fraction"] == 0.98 and t0["insertion_loss_db"] is None
    assert t1["compressed_slot_energy_fraction"] == 1.5
    assert t1["denominator"].endswith("J/m")
    assert m0["crosstalk_db"] is None and m0["unwanted_below_floor"]
    assert m1["received_simultaneous_mean_power_w_m"] == 1.99
    assert summary["mdm_asymmetric_s_power"][0][2] == 0.7
    assert summary["mdm_differential_delay_s"] == 2e-15
    w["passed"] = False
    assert compare_reports(w, t, m)["acceptance"] == {
        "wdm": False,
        "tdm": True,
        "mdm": True,
    }
    assert not compare_reports(w, t, m)["passed"]
    del m["asymmetric"]
    with pytest.raises(ValueError, match="physical device"):
        compare_reports(w, t, m)


def test_svg_uses_measured_series_and_distinct_axes(tmp_path):
    w, t, m = known_reports()
    report = {
        "summary": compare_reports(w, t, m),
        "experiments": {"wdm": w, "tdm": t, "mdm": m},
    }
    p = tmp_path / "plot.svg"
    write_svg(report, p)
    root = ET.parse(p).getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert len(root.findall(".//s:polyline", ns)) == 4
    text = " ".join(x.text or "" for x in root.findall(".//s:text", ns))
    assert "Frequency (THz)" in text and "Time (fs)" in text and "power matrix" in text
    assert "WDM drop: desired 91.000%" in text and "TDM b: desired 101.000%" in text
    assert "MDM mode-0: desired 100.000%" in text
    t["actual_runs"]["compressed_combined"][1]["envelope_times_s"] = [0, 2e-14, 3e-14]
    with pytest.raises(ValueError, match="common actual time grid"):
        write_svg(report, p)
