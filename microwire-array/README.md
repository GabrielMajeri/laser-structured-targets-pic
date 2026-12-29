# Laser interacting with a microwire array

This directory reproduces the numerical results from the paper [_Microengineering Laser Plasma Interactions at Relativistic Intensities_](https://doi.org/10.1103/PhysRevLett.116.085002), Jiang et al., PRL 116, 085002 (2016). It is an independent reproduction using the open-source [WarpX](https://warpx.readthedocs.io/en/latest/index.html) PIC code.

---

## 1. WarpX Build Requirements

Build WarpX from source with CUDA (or CPU), MPI, and both 2D and 3D dimensions:

```bash
cmake -S /path/to/WarpX -B /path/to/WarpX/build \
  -DWarpX_COMPUTE=CUDA \
  -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DWarpX_DIMS="2;3" \
  -DWarpX_FFT=OFF \
  -DWarpX_OPENPMD=ON \
  -DWarpX_PYTHON=OFF
cmake --build /path/to/WarpX/build -j 8
```

- `WarpX_FFT=OFF` is intentional here: for sharp, overdense solid targets ($n_e = 300\,n_c$), the FDTD **CKC** solver (`algo.maxwell_solver = ckc`) is preferred over spectral PSATD (avoids ringing/FFT communication overhead).
- `openPMD` does not require HDF5/ADIOS2 for this workflow — all input decks output native AMReX `plotfile`s and plain-text `ReducedDiags`.
- Load the same CUDA and MPI modules at runtime that were used during compilation (configurable in `submit_h100.slurm` via `CUDA_MODULE` and `MPI_MODULE`).

---

## 2. Quick Start (1× H100)

`submit_h100.slurm` resolves the WarpX binary via `WARPX_BIN`, `WARPX_BUILD_DIR` (`${WARPX_BUILD_DIR}/bin/warpx.${DIM}`), or `PATH`.

```bash
export WARPX_BUILD_DIR=/path/to/WarpX/build

# Native 2D3V fast sweep (~18 s per 93 fs run on 1x H100)
sbatch microwire-array/submit_h100.slurm
sbatch --export=ALL,DIM=2d,TARGET=foil microwire-array/submit_h100.slurm
sbatch --export=ALL,DIM=2d,EXTRA_ARGS="my_constants.s_wire=5.0*lambda0" microwire-array/submit_h100.slurm
sbatch --export=ALL,DIM=2d,EXTRA_ARGS="my_constants.s_wire=9.0*lambda0" microwire-array/submit_h100.slurm

# Quasi-2D3V slab run using warpx.3d (nz = 4, periodic in z)
sbatch --export=ALL,DIM=3d,TARGET=nanowire microwire-array/submit_h100.slurm
sbatch --export=ALL,DIM=3d,TARGET=foil microwire-array/submit_h100.slurm

# Offline diagnostics & paper-style figures (requires only numpy, scipy, matplotlib)
python3 microwire-array/analyze_diagnostics.py \
    microwire-array/runs/2d_nanowire_<JOBID> \
    --control microwire-array/runs/2d_foil_<JOBID>

python3 microwire-array/plot_paper_figures.py \
    microwire-array/runs/2d_nanowire_<JOBID> \
    --control microwire-array/runs/2d_foil_<JOBID> \
    --sweep "Spacing 5λ0=microwire-array/runs/s5" \
            "Spacing 7λ0=microwire-array/runs/s7" \
            "Spacing 9λ0=microwire-array/runs/s9" \
            "Flat foil=microwire-array/runs/foil"
```

An optional PICMI script is provided in `run_nanowire_picmi.py` (`--mode q2d` or `--mode 2d`). It requires WarpX built with `-DWarpX_PYTHON=ON` matching your active Python interpreter and `WARPX_BUILD_DIR` (or `WARPX_SITE_PACKAGES`) set.

---

## 3. Physics & Input-Deck Notes

### Decoupled Field vs. Particle Boundary Conditions
In WarpX (`Source/Particles/ParticleBoundaries.cpp`, `detail::check_consistency`), mixing `periodic` EM fields with `absorbing` particles on the same axis triggers a hard assertion:

> `"field and particle boundary must be periodic in both lo and hi"`

Removing charged particles at a periodic EM boundary without an absorbing field layer violates local charge conservation ($\nabla \cdot \mathbf{E} = \rho/\varepsilon_0$). Because the Gaussian waist $\sigma_0 = 4\lambda_0$ falls to $\exp(-(10/4)^2) \approx 1.9 \times 10^{-3}$ at $|y|, |z| = 10\lambda_0$, the default decks use **`pml` fields + `absorbing` particles** on the transverse boundaries (with commented-out strictly-`periodic` alternatives in `inputs_nanowire_q2d`).

### Material Discrepancy: Carbon vs. "Si array"
In the cold, preionized, collisionless baseline model ($n_e = 300\,n_c$, $n_i = n_e / Z$), ion acceleration depends only on $q_i / m_i \propto Z / A$. Fully ionized $\text{C}^{6+}$ ($A=12, Z=6$) and $\text{Si}^{14+}$ ($A=28, Z=14$) both have **$A/Z = 2.00$**, so the carbon vs. "Si array" label discrepancy has **zero effect** on baseline preionized dynamics.

### Numerical Stability at $n_e = 300\,n_c$
- **Resolution ($\Delta x = \lambda_0 / 32 = 25\text{ nm}$)**: Cold skin depth is $l_s \approx 7.3\text{ nm}$, while the relativistically corrected skin depth at $a_0 = 21$ ($\gamma \approx \sqrt{1 + a_0^2/2} \approx 14.9$) is $l_{s,\text{rel}} \approx 28.4\text{ nm}$. Use $\lambda_0/64$ if studying low-$a_0$ pre-pulse heating.
- **Solver & CFL**: `algo.maxwell_solver = ckc` with `warpx.cfl = 0.99` minimizes numerical dispersion ($v_\phi < c$) along `+x` on a cubic/square grid.
- **Particle shape & filtering**: `algo.particle_shape = 3` (cubic B-spline) + `algo.current_deposition = esirkepov` + 2-pass compensated binomial filtering (`warpx.use_filter = 1`, `warpx.filter_npass_each_dir = 2 2`, `warpx.use_filter_compensation = 1`) + $\ge 16$ electron ppc suppresses cold-plasma finite-grid instability at $300\,n_c$.
- **Load balancing**: For 1× H100, use large boxes (`amr.max_grid_size = 512` in 2D, `256` in quasi-2D3V). For multi-GPU runs, reduce to `64`–`128` with `algo.load_balance_intervals = 200` and `heuristic` cost updates.

---

## 4. Diagnostics & Results Summary

`analyze_diagnostics.py` and `plot_paper_figures.py` generate figures in `<run_dir>/analysis/` directly from AMReX plotfiles and reduced diagnostics:
1. `paper_fig1_reproduction.png` — Density & crimson laser-pulse evolution ($T \approx 30, 60, 93\text{ fs}$) plus electron spectrum vs. flat foil with $kT_e$ fit.
2. `paper_fig2_dla_zoom.png` — Zoomed inter-wire channel with bipolar field phase overlay, $\lambda_0/2$ guides (showing $\lambda_0$ bunch periodicity and $\lambda_0/2$ stagger), and return-current magnetic field map.
3. `paper_fig3_2d_sweep.png` — Spacing sweep (`5λ₀`, `7λ₀`, `9λ₀` vs. flat foil) for all and forward-going ($p_x > 0$) electrons.
4. `fft_phase_velocity.png`, `bunch_spacing.png`, `return_current_bz.png`, `energy_spectrum.png` — Detailed verification diagnostics.

| Quantity | WarpX 2D (`s_w = 7λ₀`) | Paper 3D PIC (Fig. 1d) | Paper Experiment (Fig. 3) |
|---|---|---|---|
| **Hot-electron slope $kT_e$** | **17.3 MeV** | ~16 MeV | ~11–18 MeV |
| **Flat-foil cutoff** | ~32 MeV | ~20 MeV | ~25–35 MeV |
| **Microwire tail cutoff** | >140 MeV (150 MeV diag cap) | ~90 MeV | 60–70 MeV (after 20 µm Cu foil) |
| **On-axis phase velocity $v_\phi / c$** | **0.9924** | ≈ 1.0 | — |

---

## 5. Limitations of This Reproduction

- **2D planar vs. 3D cylindrical geometry**: The fast sweep uses native 2D3V (`warpx.2d`) slab geometry, where fields decay transversely as $1/\sqrt{r}$ rather than $1/r$ in 3D. This keeps channel fields slightly stronger over the full $25\lambda_0$ wire length, producing a higher electron cutoff (>140 MeV vs. ~90 MeV in the paper's 3D PIC) even though $kT_e$ matches closely.
- **No Fig. 1(e) transverse cross-section yet**: Reproducing the $3\lambda_0 \times 3\lambda_0$ cylindrical $(y, z)$ cross-section showing radial $E_r$ and azimuthal $B_\theta$ return-current rings around a single microwire requires a full 3D `warpx.3d` simulation.
- **Boundary condition mismatch vs. paper description**: The paper describes periodic EM fields with absorbing particle boundaries in $y$ and $z$. As noted above, WarpX enforces matching periodicity for fields and particles on the same axis, so the default decks use `pml` fields + `absorbing` particles instead.
- **Idealized cold, preionized, collisionless plasma**: Baseline runs omit dynamic field ionization (ADK), Coulomb collisions, Bremsstrahlung/QED radiation reaction, and target pre-plasma scale length. Consequently, C and Si behave identically at full ionization ($A/Z = 2.0$), whereas real experiments involve partial ionization and collisional/resistive return currents.
- **Experimental rear-side Cu foil & acceptance**: In the experiment (Fig. 3), a 20-µm-thick Cu foil on the rear side attenuates and decelerates escaping electrons, and the spectrometer measures a finite solid angle. Our spectra record all electrons (or all $p_x > 0$) inside the simulation box without rear-foil transport modeling.
- **Laser model approximation**: The laser is injected from a flat antenna plane (`parse_field_function`) with a $\sin^2$ temporal envelope and Gaussian transverse profile rather than a tightly focused paraxial/Laguerre-Gauss beam waist positioned inside the wire array.

---

## 6. Debugging Checklist

1. **`Could not locate warpx.2d` / `warpx.3d`**: Export `WARPX_BUILD_DIR=/path/to/WarpX/build`, set `WARPX_BIN`, or add the binary directory to `PATH`.
2. **`run_nanowire_picmi.py` fails with `ModuleNotFoundError` / ABI mismatch**: Verify WarpX was built with `-DWarpX_PYTHON=ON` against the same Python version as your active environment (with `numpy` and `picmistandard` installed), and set `WARPX_BUILD_DIR`. Otherwise use the C++ input decks directly.
3. **Assert: `"field and particle boundary must be periodic in both lo and hi"`**: Never mix `periodic` and `absorbing` on the same axis. Use `pml` fields + `absorbing` particles or `periodic` for both.
4. **Laser amplitude is tiny (`<= 1 V/m`)**: `parse_field_function` ignores `laser1.e_max`; ensure `E0 *` is explicitly inside `laser1.field_function(X,Y,t)`.
5. **`elec_spec.txt` puts all electrons in bin 0**: In `ParticleHistogram`, `ux, uy, uz` are already $u/c$ (do not divide by `clight^2`).
6. **MPI / CUDA library errors on GPU compute nodes**: Load matching runtime modules (e.g. `module load cuda/13.5.1 mpi/openmpi/5.0.11`) by setting `CUDA_MODULE` and `MPI_MODULE`.
7. **Energy blowup / NaN fields**: Keep `warpx.cfl <= 0.99`, `algo.current_deposition = esirkepov`, `algo.particle_shape = 3`, `warpx.use_filter = 1` (`2 2` passes), and $\Delta x \le \lambda_0 / 32$.
