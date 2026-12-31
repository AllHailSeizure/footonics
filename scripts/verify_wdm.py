"""Reproduce fixed WDM design sweeps and separate/dual physical experiments.

Example: python scripts/verify_wdm.py --cpw 16 --cpw 32 --output wdm.json
Use --sweep-only to investigate without asserting simultaneous/solo gates.
Outputs are observational numerical evidence; do not commit generated JSON.
"""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import time

import numpy as np

from footonics import wdm


def encode(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return np.stack([value.real, value.imag], axis=-1).tolist()
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported report value {type(value).__name__}")


def provenance():
    root = Path(wdm.__file__).parent
    sources = [
        "wdm.py",
        "waveguide_ports.py",
        "receiver.py",
        "waveguide_device.py",
        "fdtd/yee.py",
        "fdtd/pml.py",
        "reference/coupled.py",
    ]
    return {
        "package_version": metadata.version("footonics"),
        "numpy": np.__version__,
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in sources
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpw", action="append", type=int)
    p.add_argument("--design", choices=("graded", "curved"), default="graded")
    p.add_argument("--sweep-only", action="store_true")
    p.add_argument("--settle-periods", type=int, default=48)
    p.add_argument("--window-periods", type=int, default=16)
    p.add_argument("--extra-cladding-wl", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = {
        "schema": "footonics.wdm.v1",
        "complex_encoding": "arrays have trailing [real, imag] pair; exp(-i omega t)",
        "scope": "lossless nondispersive isotropic 2D TM_z dielectric; localized finite-plane ports",
        "provenance": provenance(),
        "runs": [],
    }
    for cpw in args.cpw or [16]:
        t = time.perf_counter()
        run = wdm.run_wdm(
            cpw,
            design=args.design,
            singles=not args.sweep_only,
            settle_periods=args.settle_periods,
            window_periods=args.window_periods,
            extra_cladding_wl=args.extra_cladding_wl,
        )
        run["continuum_design"] = [
            wdm.continuum_design(f, design=args.design) for f in run["frequencies_hz"]
        ]
        run["wall_s"] = time.perf_counter() - t
        report["runs"].append(run)
        # Persist each completed mesh before attempting the next.
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        temp.write_text(
            json.dumps(report, default=encode, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        temp.replace(args.output)
        print(
            f"{cpw=}, routing={run['routing_passed']}, steady={run['steady_passed']}, "
            f"conservation={run['conservation_passed']}, "
            f"linearity={run['linearity']}, passed={run['passed']}, wall={run['wall_s']:.2f}s",
            flush=True,
        )
    if not all(r["conservation_passed"] for r in report["runs"]):
        return 1
    if not args.sweep_only and not all(r["passed"] for r in report["runs"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
