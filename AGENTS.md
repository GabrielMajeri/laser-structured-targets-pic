# AGENTS.md

Operational guide for AI coding agents working in `laser-structured-targets-pic` (WarpX PIC simulations of relativistic laser interactions with structured solid targets).

## Repository Layout

- Each experiment lives in its own top-level directory (currently [`microwire-array/`](microwire-array/)).
- Keep declarative WarpX input decks (`inputs_*`), SLURM scripts (`submit_*.slurm`), optional PICMI scripts, and post-processing scripts inside each experiment directory.
- Do **not** commit simulation outputs in `runs/` or Python caches in `__pycache__/`.

## Configurable WarpX Path

Never hardcode local user paths or build directories in scripts, input decks, or docs. Resolve the WarpX binary using this precedence:

1. `WARPX_BIN` (explicit path to `warpx.2d` or `warpx.3d`)
2. `WARPX_BUILD_DIR` (expects `${WARPX_BUILD_DIR}/bin/warpx.${DIM}`)
3. `PATH` lookup (`warpx.2d` / `warpx.3d`)

For optional PICMI scripts (`run_nanowire_picmi.py`), resolve `pywarpx` via `WARPX_SITE_PACKAGES` or `${WARPX_BUILD_DIR}/lib/site-packages`.

## Core Commands

- **Submit 2D or quasi-2D3V run on Slurm GPU node** (single H100):
  ```bash
  WARPX_BUILD_DIR=/path/to/WarpX/build sbatch microwire-array/submit_h100.slurm
  WARPX_BUILD_DIR=/path/to/WarpX/build sbatch --export=ALL,DIM=2d,TARGET=foil microwire-array/submit_h100.slurm
  WARPX_BUILD_DIR=/path/to/WarpX/build sbatch --export=ALL,DIM=3d,TARGET=nanowire microwire-array/submit_h100.slurm
  ```
  Override `CUDA_MODULE` / `MPI_MODULE` if your cluster uses different module names (defaults: `cuda/13.5.1` and `mpi/openmpi/5.0.11`).
- **Parameter sweep override**:
  ```bash
  WARPX_BUILD_DIR=/path/to/WarpX/build sbatch --export=ALL,DIM=2d,EXTRA_ARGS="my_constants.s_wire=5.0*lambda0" microwire-array/submit_h100.slurm
  ```
- **Sync Python environment** (Python 3.15+, managed via `uv`):
  ```bash
  uv sync
  ```
- **Offline diagnostics & paper-style figures** (zero `yt`/`h5py`/`openpmd_api` dependencies; requires only `numpy`, `scipy`, `matplotlib`):
  ```bash
  uv run python microwire-array/analyze_diagnostics.py microwire-array/runs/<run_dir> --control microwire-array/runs/<foil_dir>
  uv run python microwire-array/plot_paper_figures.py microwire-array/runs/<run_dir> --control microwire-array/runs/<foil_dir>
  ```
- **Linting, type checking & shell syntax**:
  ```bash
  uv run ruff check microwire-array/
  uv run ty check microwire-array/
  bash -n microwire-array/submit_h100.slurm
  ```

## WarpX Physics & Input-Deck Guardrails

- **`parse_field_function` ignores `laser1.e_max`**: `LaserProfileFieldFunction.cpp` returns the parser output directly without multiplying by `e_max`. Always multiply `laser1.field_function(X,Y,t)` explicitly by `E0` (in V/m).
- **Two distinct momentum units**:
  - In `ParticleHistogram` reduced diagnostics (`histogram_function(t,x,y,z,ux,uy,uz)`), `ux, uy, uz` are **already dimensionless $u/c$** — do **not** divide by `clight^2`.
  - In AMReX plotfile binary particle dumps (`Level_0/DATA_*`), `momentum_{x,y,z}` are in SI **`kg·m/s`** ($m_e \gamma v$) — divide by `m_e * c` to obtain $u/c$.
- **2D Cartesian axes**: WarpX 2D uses the `(x, z)` plane (no spatial `y` axis). For in-plane p-polarization, set `laser1.polarization = 0.0 0.0 1.0` (`E_z` in-plane, `B_y` out-of-plane) and place wires at `z = +-0.5*s_wire`. Keep 3D parser signatures: `density_function(x,y,z)` and `histogram_function(t,x,y,z,ux,uy,uz)`.
- **Decoupled field vs. particle BCs**: WarpX's `ParticleBoundaries.cpp` hard-asserts that both field and particle BCs must be `periodic` together on any periodic axis. Never mix `periodic` fields with `absorbing` particles on the same axis; use `pml` fields + `absorbing` particles on transverse open boundaries instead.
- **Input-deck syntax quirks**:
  - Use `warpx.pml_ncell` (not `boundary.pml_ncell`).
  - Use lowercase current component names in `fields_to_plot` (`jx`, `jy`, `jz`).
  - Omit `species_type` for custom `charge`/`mass` ions (`species_type = ion` is invalid).
- **Numerical stability at $n_e = 300\,n_c$**: Default to `algo.maxwell_solver = ckc`, `warpx.cfl = 0.99`, `algo.particle_shape = 3`, `algo.current_deposition = esirkepov`, `warpx.use_filter = 1` with 2 compensated passes (`warpx.filter_npass_each_dir = 2 2`, `warpx.use_filter_compensation = 1`), $\ge 16$ electron ppc (`4 4` in 2D, `4 4 1` in quasi-2D3V), and $\Delta x \le \lambda_0 / 32$ ($25\text{ nm}$ to resolve the relativistic skin depth $l_{s,\text{rel}} \approx 28.4\text{ nm}$ at $a_0 = 21$).

## Verification Checklist

- Check `diags/reducedfiles/field_max.txt` early to confirm `max_Ey` (3D) or `max_Ez` (2D) ramps smoothly to $\sim 10^{14}\text{ V/m}$ and stays bounded without cold-plasma finite-grid blowup.
- Confirm total energy evolution in `energy_spectrum.png` stays smooth and `fft_phase_velocity.png` shows the laser mode near $\omega = c k_x$ ($v_\phi / c \approx 1$).
- Verify `uv run ruff check`, `uv run ty check`, and `bash -n` pass after editing scripts.
