# Footonics

Footonics is a research-oriented photonics simulation laboratory for exploring how electromagnetic waves carry information through optical systems.

The goal is to model physical wave propagation, optical components and multiplexed signals, and quantify what reaches the receiver. Planned capabilities include wavelength-, time-, polarization- and spatial-mode multiplexing and inverse design of optical components.

This is an initial repository scaffold, not a working physics solver. The project outline and milestone specifications will live in the [wiki](https://github.com/AllHailSeizure/footonics/wiki) and [issues](https://github.com/AllHailSeizure/footonics/issues).

## Development

Python 3.11 or newer.

```sh
python -m pip install -e ".[dev]"
python -m pytest
python scripts/repo_hygiene.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for milestone naming, independent validation, and the mandatory Codex review loop.

## License

[MIT](LICENSE.md).
