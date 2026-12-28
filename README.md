# Footonics

Footonics is a research-oriented photonics simulation laboratory for exploring how electromagnetic waves carry information through optical systems, with an emphasis on quantitative validation and experimental comparisons.

## Implemented

- **M1 — Electromagnetic propagation:** a 2D SI-unit Yee FDTD reference solver for both z-invariant polarizations; calibrated directional sources and flux measurements, graded absorbing boundaries, and independently benchmarked Fresnel/slab scattering.
- **M2 — Guided modes and waveguide devices:** a fixed-frequency bound-mode eigensolver validated against independent symmetric and asymmetric continuum slab solutions; Yee-consistent guided sources and modal ports; calibrated stratified guide absorbers; reciprocal device scattering with a separately measured closed flux contour; and a validated ideal parallel-coupler benchmark.

- **M3 — Optical multiplexing:** calibrated coherent spectral channels, measured wavelength-selective bar/drop routing, time-slot energy and guard-interval leakage in a zero-start straight guide, and simultaneous spatial modes with an intentionally asymmetric physical mode-conversion device. All comparisons retain independent controls, measured power denominators and numerical limits.

The current physical scope is linear, isotropic, lossless, nondispersive, nonmagnetic, z-invariant 2D dielectric geometry. No claim of full-vector 3D devices, material dispersion, general polarization coupling, or fabricated-device prediction.

## Run the laboratory

Python 3.11 or newer. Install from the checkout:

```sh
python -m pip install -e ".[dev]"
python -m footonics.waveguide_lab --output guide-lab.json
python -m footonics.waveguide_lab --polarization TE_z --mode-order 1 --cpw 32 --output guide-lab-te.json
python -m footonics.multiplex_lab --output multiplex-lab.json --svg multiplex-lab.svg
```

The laboratory produces machine-readable SI configuration, mode fields and eigenvalues, calibrated complex port spectra, raw time-resolved Poynting flux, a group-delay comparison, and a physical coupler trace with an independent continuum reference. It records source hashes, numerical acceptance, and scope limitations. Raw single-frequency modal coefficients are not automatically a broadband receiver envelope; M3 aligns the eigenmode phase gauge across frequencies before reconstruction, while preserving physical propagation phase.

The comparative multiplexing laboratory runs actual 2D electromagnetic experiments, not a concatenation of nominal channel signals. It exports full calibrated complex spectra, associated power or energy, time series, device/guide geometry, mesh, phase convention, source hashes, per-channel measurements and acceptance outcomes; an optional SVG plots WDM routing, TDM received waveforms and the MDM center-frequency scattering matrix. These are separate configurations, not a common-link performance ranking or claim of fabricated-device performance. WDM reports sampled bandwidth brackets, TDM reports guard-interval leakage and measured delay, and MDM distinguishes desired second-mode excitation from unwanted modal transfer. See the [project wiki](https://github.com/AllHailSeizure/footonics/wiki) and [issues](https://github.com/AllHailSeizure/footonics/issues) for test gates, measurements, and remaining work. No PyPI release is implied by these source-checkout instructions.

## Development

```sh
python -m pytest
python scripts/repo_hygiene.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for ordered milestones, independent validation, and the mandatory Codex review loop.

## License

[MIT](LICENSE.md).
