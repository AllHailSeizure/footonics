# Footonics

Footonics is a research-oriented photonics simulation laboratory for exploring how electromagnetic waves carry information through optical systems, with an emphasis on quantitative validation and experimental comparisons.

## Implemented

- **M1 — Electromagnetic propagation:** a 2D SI-unit Yee FDTD reference solver for both z-invariant polarizations; calibrated directional sources and flux measurements, graded absorbing boundaries, and independently benchmarked Fresnel/slab scattering.
- **M2 — Guided modes and waveguide devices:** a fixed-frequency bound-mode eigensolver validated against independent symmetric and asymmetric continuum slab solutions; Yee-consistent guided sources and modal ports; calibrated stratified guide absorbers; reciprocal device scattering with a separately measured closed flux contour; and a validated ideal parallel-coupler benchmark.

The current physical scope is linear, isotropic, lossless, nondispersive, nonmagnetic, z-invariant 2D dielectric geometry. No claim of full-vector 3D devices, material dispersion, general polarization coupling, or fabricated-device prediction.

## Run the laboratory

Python 3.11 or newer. Install from the checkout:

```sh
python -m pip install -e ".[dev]"
python -m footonics.waveguide_lab --output guide-lab.json
python -m footonics.waveguide_lab --polarization TE_z --mode-order 1 --cpw 32 --output guide-lab-te.json
```

The laboratory produces machine-readable SI configuration, mode fields and eigenvalues, calibrated complex port spectra, raw time-resolved Poynting flux, a group-delay comparison, and a physical coupler trace with an independent continuum reference. It records source hashes, numerical acceptance, and scope limitations. Raw single-frequency modal coefficients are **not** a validated time-domain receiver envelope: M3 will establish a shared across-frequency phase gauge.

M3 will add wavelength-, time-, and spatial-mode division multiplexing, comparing insertion loss, crosstalk, bandwidth and signal recovery. See the [project wiki](https://github.com/AllHailSeizure/footonics/wiki) and [issues](https://github.com/AllHailSeizure/footonics/issues) for test gates, measurements, and remaining work. No PyPI release is implied by these source-checkout instructions.

## Development

```sh
python -m pytest
python scripts/repo_hygiene.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for ordered milestones, independent validation, and the mandatory Codex review loop.

## License

[MIT](LICENSE.md).
