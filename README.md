# Laser interaction with structured targets

## Summary

This repo contain config files for simulating various setups of interaction between lasers and structured targets (e.g. nanowires). Unlike my [other repo](https://github.com/GabrielMajeri/electrodynamics-simulations), the codes here use the [particle-in-cell](https://en.wikipedia.org/wiki/Particle-in-cell) (PIC) method. The framework of choice is the high-quality, open source [WarpX](https://warpx.readthedocs.io/en/latest/index.html) library.

## Experiments

- [`microwire-array`](microwire-array): reproduction of the results from the paper [_Microengineering Laser Plasma Interactions at Relativistic Intensities_](https://doi.org/10.1103/PhysRevLett.116.085002), Jiang et al., PRL 116, 085002 (2016).

## License

Unless otherwise mentioned, all code in this repo is released under the permissive [MIT license](LICENSE.txt).
