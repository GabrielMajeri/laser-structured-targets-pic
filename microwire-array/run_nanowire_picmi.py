#!/usr/bin/env python3
"""PICMI / pywarpx starter script for the periodic microwire DLA target.

Set `WARPX_BUILD_DIR=/path/to/WarpX/build` (or `WARPX_SITE_PACKAGES`) if
`pywarpx` is not already installed in your active Python environment.

- Use `--mode q2d` (default) with a 3D WarpX build (thin periodic z-slab).
- Use `--mode 2d` with a 2D WarpX build (`-DWarpX_DIMS="2;3"`).

For immediate execution without Python bindings, use the C++ input decks
(`inputs_nanowire_2d`, `inputs_nanowire_q2d`, and flat-foil controls) via
`submit_h100.slurm`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _resolve_site_packages() -> Path | None:
    if explicit := os.environ.get("WARPX_SITE_PACKAGES"):
        return Path(explicit)
    if build_dir := os.environ.get("WARPX_BUILD_DIR"):
        return Path(build_dir) / "lib" / "site-packages"
    return None


def _import_picmi():
    site_packages = _resolve_site_packages()
    if site_packages is not None and site_packages.exists():
        sp_str = str(site_packages)
        if sp_str not in sys.path:
            sys.path.insert(0, sp_str)
    try:
        from pywarpx import constants, picmi  # ty: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            f"Could not import pywarpx/picmi ({exc}).\n"
            "Ensure WarpX was built with -DWarpX_PYTHON=ON using the same Python\n"
            "version as your active environment (with numpy and picmistandard), and set:\n"
            "  WARPX_BUILD_DIR=/path/to/WarpX/build python3 run_nanowire_picmi.py\n"
            "Or run the C++ binary directly:\n"
            "  ${WARPX_BUILD_DIR}/bin/warpx.2d inputs_nanowire_2d"
        ) from exc
    return constants, picmi


def build_simulation(
    *,
    mode: str = "q2d",
    target: str = "nanowire",
    cells_per_lambda: int = 32,
    stop_time: float = 93.0e-15,
    max_steps: int | None = None,
    periodic_y: bool = False,
):
    constants, picmi = _import_picmi()

    lambda0 = 0.8e-6
    omega0 = 2.0 * constants.pi * constants.c / lambda0
    tau0 = 40.0e-15
    sigma0 = 4.0 * lambda0
    a0 = 21.0
    e0 = a0 * constants.m_e * constants.c * omega0 / constants.q_e

    nc = constants.ep0 * constants.m_e * omega0**2 / constants.q_e**2
    n_wire = 300.0 * nc
    n_foil = 25.0 * nc

    x_wire_lo = 10.0 * lambda0
    x_wire_hi = 35.0 * lambda0
    x_foil_hi = 40.0 * lambda0
    r_wire = 0.75 * lambda0
    s_wire = 7.0 * lambda0

    dx = lambda0 / cells_per_lambda
    nx = round(48.0 * lambda0 / dx)
    ny = round(20.0 * lambda0 / dx)

    y_field_bc = "periodic" if periodic_y else "pml"
    y_part_bc = "periodic" if periodic_y else "absorbing"

    if mode == "q2d":
        nz = 4
        dz_half = 0.5 * nz * dx
        grid = picmi.Cartesian3DGrid(
            number_of_cells=[nx, ny, nz],
            lower_bound=[0.0, -10.0 * lambda0, -dz_half],
            upper_bound=[48.0 * lambda0, 10.0 * lambda0, dz_half],
            lower_boundary_conditions=["pml", y_field_bc, "periodic"],
            upper_boundary_conditions=["pml", y_field_bc, "periodic"],
            lower_boundary_conditions_particles=["absorbing", y_part_bc, "periodic"],
            upper_boundary_conditions_particles=["absorbing", y_part_bc, "periodic"],
            warpx_max_grid_size=256,
            warpx_blocking_factor_x=16,
            warpx_blocking_factor_y=16,
            warpx_blocking_factor_z=4,
        )
        ppc = [4, 4, 1]
        ion_ppc = [1, 1, 1]
        laser_expr = (
            f"{e0:.16e} * (t >= 0.0) * (t <= {2.0 * tau0:.16e}) * "
            f"exp(-(X/{sigma0:.16e})**2) * "
            f"(sin(pi*t/{2.0 * tau0:.16e}))**2 * sin({omega0:.16e}*t)"
        )
    elif mode == "2d":
        # Requires WarpX rebuilt with -DWarpX_DIMS="2;3".
        # Note: in WarpX 2D Cartesian, the axes are (x, z) with polarization along y.
        grid = picmi.Cartesian2DGrid(
            number_of_cells=[nx, ny],
            lower_bound=[0.0, -10.0 * lambda0],
            upper_bound=[48.0 * lambda0, 10.0 * lambda0],
            lower_boundary_conditions=["pml", y_field_bc],
            upper_boundary_conditions=["pml", y_field_bc],
            lower_boundary_conditions_particles=["absorbing", y_part_bc],
            upper_boundary_conditions_particles=["absorbing", y_part_bc],
            warpx_max_grid_size=256,
        )
        ppc = [4, 4]
        ion_ppc = [1, 1]
        laser_expr = (
            f"{e0:.16e} * (t >= 0.0) * (t <= {2.0 * tau0:.16e}) * "
            f"exp(-(X/{sigma0:.16e})**2) * "
            f"(sin(pi*t/{2.0 * tau0:.16e}))**2 * sin({omega0:.16e}*t)"
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    solver = picmi.ElectromagneticSolver(
        grid=grid,
        method="CKC",
        cfl=0.99,
        warpx_pml_ncell=10,
    )

    laser = picmi.LaserAntenna(
        position=[lambda0, 0.0, 0.0] if mode == "q2d" else [lambda0, 0.0],
        normal_vector=[1.0, 0.0, 0.0] if mode == "q2d" else [1.0, 0.0],
    )
    laser_field = picmi.AnalyticLaser(
        field_expression=laser_expr,
        E0=e0,
        wavelength=lambda0,
        polarization_direction=[0.0, 1.0, 0.0],
        propagation_direction=[1.0, 0.0, 0.0],
        waist=sigma0,
    )

    if target == "nanowire":
        coord = "y" if mode == "q2d" else "z"
        density_expr = (
            f"((x >= {x_wire_lo:.16e})*(x <= {x_wire_hi:.16e})*"
            f"(abs(abs({coord}) - {0.5 * s_wire:.16e}) <= {r_wire:.16e}))*{n_wire:.16e} + "
            f"((x > {x_wire_hi:.16e})*(x <= {x_foil_hi:.16e}))*{n_foil:.16e}"
        )
    elif target == "foil":
        density_expr = f"((x >= {x_wire_lo:.16e})*(x <= {x_wire_lo + 5.0 * lambda0:.16e}))*{n_wire:.16e}"
    else:
        raise ValueError(f"Unknown target: {target}")

    electrons = picmi.Species(
        particle_type="electron",
        name="electrons",
        initial_distribution=picmi.AnalyticDistribution(
            density_expression=density_expr,
        ),
    )
    ions = picmi.Species(
        name="ions",
        charge=6.0 * constants.q_e,
        mass=12.0 * constants.m_u,
        initial_distribution=picmi.AnalyticDistribution(
            density_expression=f"({density_expr}) / 6.0",
        ),
    )

    sim = picmi.Simulation(
        solver=solver,
        max_time=stop_time,
        max_steps=max_steps,
        particle_shape="cubic",
        warpx_current_deposition_algo="esirkepov",
        warpx_use_filter=True,
        warpx_load_balance_intervals=200,
    )
    sim.add_species(
        electrons, layout=picmi.GriddedLayout(n_macroparticle_per_cell=ppc, grid=grid)
    )
    sim.add_species(
        ions, layout=picmi.GriddedLayout(n_macroparticle_per_cell=ion_ppc, grid=grid)
    )
    sim.add_laser(laser_field, injection_method=laser)

    sim.add_diagnostic(
        picmi.FieldDiagnostic(
            name="diag_fields",
            grid=grid,
            period=500,
            data_list=["E", "B", "J", "rho"],
            write_dir="diags",
            warpx_format="plotfile",
        )
    )
    return sim


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PICMI starter for periodic microwire DLA"
    )
    parser.add_argument("--mode", choices=["q2d", "2d"], default="q2d")
    parser.add_argument("--target", choices=["nanowire", "foil"], default="nanowire")
    parser.add_argument("--cells-per-lambda", type=int, default=32)
    parser.add_argument("--stop-time", type=float, default=93.0e-15)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--periodic-y", action="store_true")
    parser.add_argument(
        "--write-inputs", type=str, default=None, help="Dump WarpX input file and exit"
    )
    args = parser.parse_args()

    sim = build_simulation(
        mode=args.mode,
        target=args.target,
        cells_per_lambda=args.cells_per_lambda,
        stop_time=args.stop_time,
        max_steps=args.max_steps,
        periodic_y=args.periodic_y,
    )
    if args.write_inputs:
        sim.write_input_file(args.write_inputs)
    else:
        sim.step()


if __name__ == "__main__":
    main()
