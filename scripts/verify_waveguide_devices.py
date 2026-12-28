"""Reproduce the extended M2 physical device checks from an installed dev checkout.

Run python scripts/verify_waveguide_devices.py --cpw 24 --kind step taper straight
Record standard output; no generated numerical arrays are committed.
"""

from __future__ import annotations
import argparse
import runpy
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpw", type=int, choices=(16, 24, 32), default=24)
    p.add_argument(
        "--kind",
        nargs="+",
        choices=("step", "taper", "straight"),
        default=("step", "taper", "straight"),
    )
    p.add_argument("--extra-cladding", type=int, choices=(0, 2), default=0)
    args = p.parse_args()
    ns = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "tests" / "test_waveguide_device.py")
    )
    for kind in args.kind:
        ns["verify_device"](args.cpw, kind, args.extra_cladding)


if __name__ == "__main__":
    main()
