"""Smoke-test installed Footonics, from outside the source checkout."""
from importlib.metadata import version
from pathlib import Path

import footonics

assert footonics.__version__ == version("footonics")
assert "site-packages" in Path(footonics.__file__).parts or "dist-packages" in Path(footonics.__file__).parts
print(f"Footonics {footonics.__version__}: installed package smoke check passed.")
