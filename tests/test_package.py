"""Initial packaging checks, independent of any future physics implementation."""
from importlib.metadata import version

import footonics


def test_package_version():
    assert footonics.__version__ == version("footonics")
