"""Optional, expensive MDM aperture/cladding check at fixed physical geometry.

Run with the installed package: python scripts/verify_mdm.py --output report.json.
The two independent left input columns, each measured twice with different
cladding, isolate the boundary change without inventing a reversed S matrix.
The module laboratory itself separately measures all four incidence columns.
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from footonics.mdm import MdmConfig
from footonics.waveguide_device import scatter_column
from footonics.waveguide_ports import discrete_guide_basis, guided_phase_gauge


def left_columns(config):
    grid, er, cells, params = config.device_geometry()
    pol = config.polarization
    basis = discrete_guide_basis(grid, pol, er, config.frequency_hz)
    q = np.array([guided_phase_gauge((basis,), j)[0] for j in (0, 1)])
    result = []
    for j in (0, 1):
        col = scatter_column(grid, pol, cells, order=j, **params)
        if col.input_orders != (0, 1) or col.output_orders != (0, 1):
            raise ValueError("expected exactly two physical guided modes")
        canonical = np.r_[col.reflected / q, col.transmitted / q] * q[j]
        result.append((canonical, col))
        print(
            "mesh",
            config.cells_per_wavelength,
            "cladding extra",
            config.extra_cladding_wavelengths,
            "order",
            j,
            "S",
            canonical,
            "raw balance",
            col.raw_balance_error,
            flush=True,
        )
    return np.column_stack([r[0] for r in result]), [r[1] for r in result]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cells-per-wavelength", type=int, default=16)
    p.add_argument("--polarization", choices=("TM_z", "TE_z"), default="TM_z")
    args = p.parse_args()
    configs = (
        MdmConfig(
            cells_per_wavelength=args.cells_per_wavelength,
            polarization=args.polarization,
        ),
    )
    configs += (replace(configs[0], extra_cladding_wavelengths=2),)
    matrices = []
    rows = []
    for config in configs:
        matrix, columns = left_columns(config)
        matrices.append(matrix)
        rows.append(
            {
                "configuration": asdict(config),
                "s_real": matrix.real.tolist(),
                "s_imag": matrix.imag.tolist(),
                "raw_balance_errors": [float(c.raw_balance_error) for c in columns],
                "corrected_balance_errors": [
                    abs(c.corrected_guided_plus_raw_radiation - 1) for c in columns
                ],
                "lateral_raw_fraction": [c.lateral_raw_fraction for c in columns],
                "signed_x_residual_fraction": [
                    c.unassigned_x_raw_fraction for c in columns
                ],
                "discarded_fraction": [c.aperture_discarded_fraction for c in columns],
            }
        )
    diff = float(np.max(abs(matrices[1] - matrices[0])))
    passed = diff <= 0.02 and all(
        max(r["raw_balance_errors"]) <= 0.02
        and max(r["corrected_balance_errors"]) <= 0.02
        and max(r["discarded_fraction"]) <= 1e-6
        for r in rows
    )
    print(
        "max left-column complex boundary difference",
        diff,
        "passed",
        passed,
        flush=True,
    )
    args.output.write_text(
        json.dumps(
            {
                "schema": "footonics.mdm.boundary.v1",
                "experiments": rows,
                "maximum_complex_difference": diff,
                "difference_gate": 0.02,
                "passed": bool(passed),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
