"""Reproducible comparative WDM/TDM/MDM optical laboratory.

The experiments share SI units and a directional power convention, but do
not share a common device, observation bandwidth or signal power budget.
Keep the channel-level denominators and calibration limits visible.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys

import numpy as np

from .mdm import MdmConfig, mdm_report
from .tdm import TDMConfig, json_ready, run_tdm
from .wdm import continuum_design, run_wdm


def _source_provenance():
    root = Path(__file__).resolve().parent
    sources = (
        "multiplex_lab.py",
        "receiver.py",
        "wdm.py",
        "tdm.py",
        "mdm.py",
        "waveguide_ports.py",
        "waveguide_device.py",
        "fdtd/yee.py",
        "fdtd/pml.py",
        "reference/slab.py",
        "reference/coupled.py",
    )
    return {
        "package_version": metadata.version("footonics"),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in sources
        },
    }


def compare_reports(wdm, tdm, mdm):
    """Channel-level comparison; do not rank unlike devices or average dB.

    WDM is actual simultaneous design-pair line-power routing.
    TDM uses actual simultaneous received slot energy, separate isolated-slot
    leakage and delay; its gate energy includes coherent interference.
    MDM straight control uses independent cross-mode leakage versus
    intentionally present second mode; asymmetric-device S remains separate.
    """
    if tdm["schema"] != "footonics.tdm.v1" or mdm["schema"] != "footonics.mdm.v1":
        raise ValueError("unsupported report schema")
    if len(wdm["dual_design_rows"]) != 2:
        raise ValueError("WDM requires the actual dual-design measurement")
    if "asymmetric" not in mdm:
        raise ValueError("MDM comparative experiment requires physical device")
    rows = []
    for channel in wdm["dual_design_rows"]:
        name = channel["design_channel"]
        metrics = channel[name]
        rows.append(
            {
                "method": "WDM",
                "channel": name,
                "frequency_hz": channel["frequency_hz"],
                "wavelength_m": channel["wavelength_m"],
                "denominator": "measured incident line power, W/m",
                "desired_fraction": metrics["transmission"],
                "insertion_loss_db": metrics["insertion_loss_db"],
                "crosstalk_ratio": metrics["crosstalk_ratio"],
                "crosstalk_db": metrics["crosstalk_db"],
                "unwanted_below_floor": metrics["unwanted_below_floor"],
                "delay_s": None,
            }
        )
    for j, name in enumerate(tdm["cases"]["separated"]["slot_ids"]):
        sep, comp = tdm["cases"]["separated"], tdm["cases"]["compressed"]
        rows.append(
            {
                "method": "TDM",
                "channel": name,
                "denominator": "isolated measured input slot energy, J/m",
                "launch_energy_j_m": sep["isolated_launch_energy_j_m"][j],
                "received_slot_energy_j_m": sep[
                    "actual_combined_output_slot_energy_j_m"
                ][j],
                "desired_fraction": sep["output_slot_energy_ratio"][j],
                # Not an insertion-loss measurement: overlapping coherent slots
                # can contribute cross terms to the local integrated gate.
                "insertion_loss_db": None,
                "crosstalk_ratio": sep["isolated_adjacent_leakage_ratio"][j],
                "crosstalk_db": sep["isolated_adjacent_leakage_db"][j],
                "compressed_slot_energy_fraction": comp["output_slot_energy_ratio"][j],
                "compressed_leakage_db": comp["isolated_adjacent_leakage_db"][j],
                "delay_s": sep["isolated_delay"][j]["modal_centroid_s"],
                "continuum_delay_s": sep["isolated_delay"][j]["continuum_centroid_s"],
            }
        )
    for c in mdm["straight"]["channels"]:
        metrics = c["metrics"]
        rows.append(
            {
                "method": "MDM",
                "channel": f"mode-{c['mode_order']}",
                "denominator": "independently launched modal mean power, W/m",
                "launch_mean_power_w_m": c["launch_mean_power_w_m"],
                "received_independent_mean_power_w_m": c[
                    "received_independent_mean_power_w_m"
                ],
                "received_simultaneous_mean_power_w_m": c[
                    "received_simultaneous_mean_power_w_m"
                ],
                "desired_fraction": metrics["transmission"],
                "insertion_loss_db": metrics["insertion_loss_db"],
                "crosstalk_ratio": metrics["crosstalk_ratio"],
                "crosstalk_db": metrics["crosstalk_db"],
                "unwanted_below_floor": metrics["unwanted_below_floor"],
                "delay_s": c["group_delay_s"],
                "continuum_delay_s": c["continuum_group_delay_s"],
            }
        )
    if len(rows) != 6:
        raise ValueError("comparison requires two channels per method")
    acceptance = {
        "wdm": bool(wdm["passed"]),
        "tdm": bool(tdm["acceptance"]["passed"]),
        "mdm": bool(mdm["passed"]),
    }
    return {
        "channels": rows,
        "wdm_sampled_passbands": wdm["sampled_passbands"],
        "tdm_guard_s": {k: v["guard_interval_s"] for k, v in tdm["cases"].items()},
        "mdm_differential_delay_s": mdm["straight"]["differential_delay_s"],
        "mdm_asymmetric_s_power": mdm["asymmetric"]["s_power"],
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
        "comparison_limits": [
            "Not a common-link performance ranking: geometries, windows, modal bases and bandwidths differ.",
            "Channel energy ratios for coherent TDM gates can exceed unity without optical gain.",
            "WDM passband endpoints are measured sample brackets, not an interpolated cutoff or bit-rate claim.",
            "MDM unwanted modal power is from independent controls; the second intended channel is not crosstalk.",
            "MDM asymmetric-device S is measured at the center frequency, not full broadband response.",
            "Below-floor dB values remain null; neither clipping nor invented BER is used.",
            "No full-vector 3D, fabricated device, PDM coupling, material dispersion or electronics switching.",
        ],
    }


def run_comparative(
    *, wdm_cpw=16, tdm_cpw=24, mdm_cpw=24, tdm_polarization="TM_z", progress=None
):
    """Perform real electromagnetic experiments, sequentially to bound memory."""

    def tick(name):
        if progress is not None:
            progress(name)

    tick("WDM")
    wdm = run_wdm(wdm_cpw, singles=True, design="graded")
    wdm["continuum_design"] = [
        continuum_design(f, design="graded") for f in wdm["frequencies_hz"]
    ]
    tick("TDM")
    tdm = run_tdm(
        TDMConfig(cells_per_wavelength=tdm_cpw, polarization=tdm_polarization)
    )
    tick("MDM")
    mdm = mdm_report(MdmConfig(cells_per_wavelength=mdm_cpw, polarization="TM_z"))
    tick("compare")
    summary = compare_reports(wdm, tdm, mdm)
    return json_ready(
        {
            "schema": "footonics.multiplex-lab.v1",
            "scope": "independently gated numerical 2D dielectric multiplexing experiments",
            "complex_encoding": "complex scalars/arrays use explicitly labeled real and imag coordinates",
            "provenance": _source_provenance(),
            "summary": summary,
            "experiments": {"wdm": wdm, "tdm": tdm, "mdm": mdm},
        }
    )


def write_svg(report, output):
    """Plot actual WDM routing, time slots and center-frequency MDM S powers.

    A self-contained SVG avoids a plotting dependency. The panels deliberately
    use separate axes and units. No graphics are reconstructed from nominal
    metrics or a continuum-design prediction.
    """
    from html import escape

    w, t, m = (report["experiments"][x] for x in ("wdm", "tdm", "mdm"))
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="880" viewBox="0 0 1100 880">',
        '<rect width="1100" height="880" fill="#fbfcfe"/>',
        '<g font-family="sans-serif" fill="#182237">',
        '<text x="45" y="42" font-size="27" font-weight="bold">Footonics · multiplexing experiments</text>',
        '<text x="45" y="69" font-size="14">Measured 2D Yee fields and calibrated modal receivers — different physical configurations</text>',
    ]

    def text(x, y, value, size=13):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}">{escape(str(value))}</text>'
        )

    def chart(x0, y0, width, height, xs, series, title, xlabel, ylabel):
        xs = np.asarray(xs, float)
        values = [np.asarray(v, float) for _, v, _ in series]
        xmin, xmax = float(xs.min()), float(xs.max())
        ymax = max(float(v.max()) for v in values) * 1.05
        if not xmax > xmin or not ymax > 0:
            raise ValueError("invalid chart data")
        text(x0, y0 - 18, title, 17)
        lines.append(
            f'<rect x="{x0}" y="{y0}" width="{width}" height="{height}" fill="white" stroke="#b4beca"/>'
        )
        for z in range(5):
            y = y0 + height - z * height / 4
            lines.append(
                f'<line x1="{x0}" y1="{y:.2f}" x2="{x0 + width}" y2="{y:.2f}" stroke="#e0e4eb"/>'
            )
            text(x0 - 42, y + 4, f"{z * ymax / 4:.3g}", 11)
        for name, ys, color in series:
            coords = " ".join(
                f"{x0 + (u - xmin) / (xmax - xmin) * width:.2f},{y0 + height - v / ymax * height:.2f}"
                for u, v in zip(xs, ys)
            )
            lines.append(
                f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>'
            )
        for i, (name, _, color) in enumerate(series):
            xx = x0 + i * 160
            lines.append(
                f'<rect x="{xx}" y="{y0 + height + 41}" width="14" height="3" fill="{color}"/>'
            )
            text(xx + 20, y0 + height + 46, name, 11)
        text(x0, y0 + height + 19, f"{xmin:.4g}")
        text(x0 + width - 50, y0 + height + 19, f"{xmax:.4g}")
        text(x0 + width / 2 - 40, y0 + height + 18, xlabel, 12)
        text(x0, y0 - 4, ylabel, 11)

    freq = np.asarray(w["frequencies_hz"]) / 1e12
    p = np.asarray([r["transmitted_power"] for r in w["rows"]])
    chart(
        85,
        132,
        440,
        240,
        freq,
        [("bar", p[:, 0], "#1975b8"), ("drop", p[:, 1], "#dd6933")],
        "WDM: calibrated port routing",
        "Frequency (THz)",
        "Power / incident",
    )
    sep = t["actual_runs"]["separated_combined"][1]
    comp = t["actual_runs"]["compressed_combined"][1]
    if not np.array_equal(sep["envelope_times_s"], comp["envelope_times_s"]):
        raise ValueError("TDM chart requires common actual time grid")
    chart(
        610,
        132,
        440,
        240,
        np.asarray(sep["envelope_times_s"]) * 1e15,
        [
            ("Separated", sep["envelope_power_w_m"], "#1975b8"),
            ("Compressed", comp["envelope_power_w_m"], "#dd6933"),
        ],
        "TDM: coherent received envelopes",
        "Time (fs)",
        "W/m",
    )
    matrix = np.asarray(m["asymmetric"]["s_power"])
    if matrix.shape != (4, 4):
        raise ValueError("expected physical four-mode port matrix")
    text(85, 482, "MDM: asymmetric-device power matrix", 17)
    text(85, 508, "Input channel →  /  output channel ↓", 13)
    size = 65
    for i in range(4):
        for j in range(4):
            a = float(matrix[i, j])
            q = round(250 - 150 * min(max(a, 0), 1))
            x = 85 + j * size
            y = 530 + i * size
            lines.append(
                f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="rgb({q},{q + min(5, 255 - q)},{min(255, q + 30)})" stroke="white"/>'
            )
            text(x + 10, y + 36, f"{a:.3f}", 12)
        text(55, 530 + i * size + 36, f"{i}")
        text(85 + i * size + 23, 523, f"{i}")
    text(395, 548, "Power matrix at measured center frequency; not full-band S.", 13)
    for i, row in enumerate(report["summary"]["channels"]):
        label = f"{row['method']} {row['channel']}: desired {100 * row['desired_fraction']:.3f}%"
        ct = row["crosstalk_db"]
        label += (
            f", crosstalk {ct:.2f} dB"
            if ct is not None
            else ", below or outside measured floor"
        )
        text(395, 585 + i * 27, label, 14)
    text(
        45,
        850,
        "Do not compare the percentages as a common-link ranking: different experiments and denominators.",
        13,
    )
    lines.append("</g></svg>")
    Path(output).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--svg", type=Path)
    p.add_argument("--wdm-cpw", type=int, default=16)
    p.add_argument("--tdm-cpw", type=int, default=24)
    p.add_argument("--mdm-cpw", type=int, default=24)
    p.add_argument("--tdm-polarization", choices=("TM_z", "TE_z"), default="TM_z")
    args = p.parse_args()
    report = run_comparative(
        wdm_cpw=args.wdm_cpw,
        tdm_cpw=args.tdm_cpw,
        mdm_cpw=args.mdm_cpw,
        tdm_polarization=args.tdm_polarization,
        progress=lambda s: print(s, flush=True),
    )
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(args.output)
    if args.svg is not None:
        write_svg(report, args.svg)
    print("Passed:", report["summary"]["passed"], flush=True)
    return 0 if report["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
