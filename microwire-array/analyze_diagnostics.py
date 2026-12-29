#!/usr/bin/env python3
"""Offline diagnostics for the WarpX quasi-2D3V periodic microwire DLA runs.

Uses only `numpy`, `scipy`, and `matplotlib` (no `yt`, `h5py`, or `openpmd_api`),
with a lightweight pure-Python AMReX 3D plotfile reader that extracts the
z-midplane 2D (x, y) slice.

Diagnostics produced in `<run_dir>/analysis/`:
  1. `fft_phase_velocity.png` — 2D (k_x, omega) FFT of E_y(x, t) from `diag_ey_xt`
     with vacuum light line omega = c * k_x and measured phase velocity v_phi / c.
  2. `bunch_spacing.png`      — 2D electron density n_e(x, y), inner-wire lineouts,
     1D FFT (lambda_0 peak), and upper/lower cross-correlation (lambda_0/2 stagger).
  3. `return_current_bz.png`  — B_z(x, y), E_y(x, y), and longitudinal-averaged
     transverse profiles comparing E_y vs. c * B_z (E_sc vs. v x B balance).
  4. `energy_spectrum.png`    — Electron energy spectrum dN/dE from `elec_spec.txt`
     (optionally overlaid with `--control <flat_foil_run_dir>`) plus energy balance.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import BinaryIO, TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate

C_LIGHT = 299792458.0
Q_E = 1.602176634e-19
LAMBDA0 = 0.8e-6
OMEGA0 = 2.0 * np.pi * C_LIGHT / LAMBDA0
EPS0 = 8.8541878128e-12
M_E = 9.1093837015e-31
N_CRIT = EPS0 * M_E * OMEGA0**2 / Q_E**2

_BOX_3D_RE = re.compile(
    r"\(\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*"
    r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*"
    r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\)"
)
_BOX_2D_RE = re.compile(
    r"\(\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*"
    r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*"
    r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\)"
)
_FAB_LINE_RE = re.compile(r"^FabOnDisk:\s+(\S+)\s+(\d+)\s*$")


class PlotfileMeta(TypedDict):
    ndim: int
    transverse_label: str
    time: float
    x: np.ndarray
    y: np.ndarray
    dx: float
    dy: float
    dz: float
    nx: int
    ny: int
    nz: int
    var_names: list[str]
    prob_lo: np.ndarray
    prob_hi: np.ndarray


def _parse_int_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in text.strip().split())


def read_amrex_plotfile_2d_slice(
    plotfile_dir: Path,
    field_names: list[str] | None = None,
    z_index: int | None = None,
) -> tuple[dict[str, np.ndarray], PlotfileMeta]:
    """Read Level_0 of an AMReX 2D or 3D plotfile and return a 2D (x, transverse) array."""
    header_path = plotfile_dir / "Header"
    lines = [
        line.strip() for line in header_path.read_text().splitlines() if line.strip()
    ]

    idx = 1  # skip HyperCLaw version line
    n_comp = int(lines[idx])
    idx += 1
    var_names = lines[idx : idx + n_comp]
    idx += n_comp
    ndim = int(lines[idx])
    if ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D or 3D AMReX plotfile, got ndim={ndim} in {plotfile_dir}"
        )
    idx += 1
    sim_time = float(lines[idx])
    idx += 1
    finest_level = int(lines[idx])
    idx += 1
    prob_lo = np.array([float(v) for v in lines[idx].split()], dtype=np.float64)
    idx += 1
    prob_hi = np.array([float(v) for v in lines[idx].split()], dtype=np.float64)
    idx += 1
    if finest_level > 0:
        idx += 1  # refinement ratio line
    box_re = _BOX_2D_RE if ndim == 2 else _BOX_3D_RE
    domain_match = box_re.search(lines[idx])
    if domain_match is None:
        raise ValueError(f"Could not parse domain box from Header line: {lines[idx]}")
    if ndim == 2:
        lo_x, lo_t, hi_x, hi_t = (int(domain_match.group(k)) for k in range(1, 5))
        lo_z, nz = 0, 1
    else:
        lo_x, lo_t, lo_z, hi_x, hi_t, hi_z = (
            int(domain_match.group(k)) for k in range(1, 7)
        )
        nz = hi_z - lo_z + 1
    nx = hi_x - lo_x + 1
    nt = hi_t - lo_t + 1
    idx += 1
    idx += 1  # steps per level line
    dx = np.array([float(v) for v in lines[idx].split()], dtype=np.float64)

    if z_index is None:
        z_index = nz // 2
    target_z = lo_z + z_index

    if field_names is None:
        requested = list(var_names)
    else:
        requested = [name for name in field_names if name in var_names]
    comp_map = {name: var_names.index(name) for name in requested}

    arrays = {name: np.zeros((nx, nt), dtype=np.float64) for name in requested}

    cell_h_path = plotfile_dir / "Level_0" / "Cell_H"
    ch_lines = cell_h_path.read_text().splitlines()

    boxes: list[tuple[int, ...]] = []
    fod_entries: list[tuple[str, int]] = []
    in_boxes = False
    for raw in ch_lines:
        line = raw.strip()
        if line.startswith("((") and not in_boxes:
            in_boxes = True
        if in_boxes:
            m = box_re.search(line)
            if m:
                boxes.append(tuple(int(m.group(k)) for k in range(1, 2 * ndim + 1)))
        if line.startswith("FabOnDisk:"):
            in_boxes = False
            fm = _FAB_LINE_RE.match(line)
            if fm:
                fod_entries.append((fm.group(1), int(fm.group(2))))

    if len(boxes) != len(fod_entries):
        raise RuntimeError(
            f"Mismatch in Cell_H: {len(boxes)} boxes vs {len(fod_entries)} FabOnDisk entries"
        )

    open_files: dict[Path, BinaryIO] = {}
    try:
        if requested:
            for box, (fname, offset) in zip(boxes, fod_entries, strict=True):
                if ndim == 2:
                    bx0, bt0, bx1, bt1 = box
                    bz0, bz1 = 0, 0
                else:
                    bx0, bt0, bz0, bx1, bt1, bz1 = box
                if not (bz0 <= target_z <= bz1):
                    continue
                bnx = bx1 - bx0 + 1
                bnt = bt1 - bt0 + 1
                bnz = bz1 - bz0 + 1
                npts = bnx * bnt * bnz
                fpath = plotfile_dir / "Level_0" / fname
                if fpath not in open_files:
                    open_files[fpath] = fpath.open("rb")
                fh = open_files[fpath]
                fh.seek(offset)
                fab_header = fh.readline().decode("ascii", errors="replace").strip()
                dtype = (
                    np.dtype("<f4")
                    if ("4," in fab_header and "8," not in fab_header)
                    else np.dtype("<f8")
                )
                raw_data = np.fromfile(fh, dtype=dtype, count=npts * n_comp)
                if raw_data.size != npts * n_comp:
                    raise RuntimeError(
                        f"Short read in {fpath}: got {raw_data.size}, expected {npts * n_comp}"
                    )
                ix0, ix1 = bx0 - lo_x, bx1 - lo_x + 1
                it0, it1 = bt0 - lo_t, bt1 - lo_t + 1
                if ndim == 2:
                    fab = raw_data.reshape((bnx, bnt, n_comp), order="F")
                    for name, cidx in comp_map.items():
                        arrays[name][ix0:ix1, it0:it1] = fab[:, :, cidx]
                else:
                    fab = raw_data.reshape((bnx, bnt, bnz, n_comp), order="F")
                    local_z = target_z - bz0
                    for name, cidx in comp_map.items():
                        arrays[name][ix0:ix1, it0:it1] = fab[:, :, local_z, cidx]
    finally:
        for fh in open_files.values():
            fh.close()

    x = prob_lo[0] + (np.arange(nx) + 0.5) * dx[0]
    y = prob_lo[1] + (np.arange(nt) + 0.5) * dx[1]
    meta: PlotfileMeta = {
        "ndim": ndim,
        "transverse_label": "z" if ndim == 2 else "y",
        "time": sim_time,
        "x": x,
        "y": y,
        "dx": float(dx[0]),
        "dy": float(dx[1]),
        "dz": float(dx[2]) if ndim == 3 else 0.0,
        "nx": nx,
        "ny": nt,
        "nz": nz,
        "var_names": var_names,
        "prob_lo": prob_lo,
        "prob_hi": prob_hi,
    }
    return arrays, meta


def _find_plotfiles(run_dir: Path, prefix: str) -> list[Path]:
    diags_dir = run_dir / "diags"
    if not diags_dir.exists():
        return []
    candidates = [
        p
        for p in sorted(diags_dir.iterdir())
        if p.is_dir() and p.name.startswith(prefix) and (p / "Header").exists()
    ]
    return candidates


def analyze_fft_phase_velocity(run_dir: Path, out_dir: Path) -> None:
    files = _find_plotfiles(run_dir, "diag_ez_xt")
    e_field = "Ez"
    if len(files) < 2:
        files = _find_plotfiles(run_dir, "diag_ey_xt")
        e_field = "Ey"
    if len(files) < 2:
        print(
            f"[FFT] Need >=2 `diag_ez_xt`/`diag_ey_xt` plotfiles, found {len(files)}; skipping."
        )
        return

    times: list[float] = []
    slices: list[np.ndarray] = []
    x_arr: np.ndarray | None = None
    dx: float = 0.0

    for pf in files:
        data, meta = read_amrex_plotfile_2d_slice(pf, field_names=[e_field])
        if e_field not in data:
            continue
        e_2d = data[e_field]
        slices.append(np.mean(e_2d, axis=1))
        times.append(meta["time"])
        x_arr = meta["x"]
        dx = meta["dx"]

    if len(slices) < 2 or x_arr is None:
        print("[FFT] Insufficient Ey(x, t) snapshots; skipping.")
        return

    ey_xt = np.stack(slices, axis=0)  # (nt, nx)
    t_arr = np.array(times)
    nt, nx = ey_xt.shape
    dt = float(np.median(np.diff(t_arr))) if nt > 1 else 1.0

    window = np.outer(np.hanning(nt), np.hanning(nx))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(ey_xt * window)))
    kx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx)) * 2.0 * np.pi
    omega = np.fft.fftshift(np.fft.fftfreq(nt, d=dt)) * 2.0 * np.pi

    k0 = 2.0 * np.pi / LAMBDA0
    pos_mask_w = omega > 0
    pos_mask_k = kx > 0
    sub = spec[np.ix_(pos_mask_w, pos_mask_k)]
    w_pos = omega[pos_mask_w]
    k_pos = kx[pos_mask_k]

    v_phi_ratio = np.nan
    if sub.size > 0 and np.max(sub) > 0:
        iw, ik = np.unravel_index(np.argmax(sub), sub.shape)
        if k_pos[ik] > 0:
            v_phi_ratio = (w_pos[iw] / k_pos[ik]) / C_LIGHT

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    im0 = axes[0].pcolormesh(
        x_arr / LAMBDA0,
        t_arr * 1e15,
        ey_xt,
        shading="auto",
        cmap="RdBu_r",
    )
    axes[0].set_xlabel(r"$x / \lambda_0$")
    axes[0].set_ylabel(r"$t$ [fs]")
    axes[0].set_title(rf"On-axis ${e_field}(x, t)$")
    fig.colorbar(im0, ax=axes[0], label=rf"${e_field}$ [V/m]")

    log_spec = np.log10(np.maximum(sub, 1e-12 * np.max(sub) + 1e-30))
    im1 = axes[1].pcolormesh(
        k_pos / k0,
        w_pos / OMEGA0,
        log_spec,
        shading="auto",
        cmap="inferno",
    )
    k_line = np.linspace(0.0, min(5.0, float(k_pos.max() / k0)), 200)
    axes[1].plot(k_line, k_line, "w--", lw=1.2, label=r"$\omega = c k_x$")
    axes[1].set_xlim(0.0, min(5.0, float(k_pos.max() / k0)))
    axes[1].set_ylim(0.0, min(5.0, float(w_pos.max() / OMEGA0)))
    axes[1].set_xlabel(r"$k_x / k_0$")
    axes[1].set_ylabel(r"$\omega / \omega_0$")
    title_str = rf"2D FFT $|{e_field}(k_x, \omega)|$"
    if np.isfinite(v_phi_ratio):
        title_str += rf" (peak $v_\phi/c = {v_phi_ratio:.3f}$)"
    axes[1].set_title(title_str)
    axes[1].legend(loc="upper left")
    fig.colorbar(im1, ax=axes[1], label=rf"$\log_{{10}}|{e_field}|$")

    out_path = out_dir / "fft_phase_velocity.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[FFT] Saved {out_path} (nt={nt}, peak v_phi/c={v_phi_ratio:.4f})")


def analyze_bunch_spacing(run_dir: Path, out_dir: Path) -> None:
    files = _find_plotfiles(run_dir, "diag_fields")
    if not files:
        print("[Bunches] No `diag_fields` plotfiles found; skipping.")
        return

    pf = files[-1]
    data, meta = read_amrex_plotfile_2d_slice(pf, field_names=["rho_electrons", "rho"])
    if "rho_electrons" in data:
        ne = -data["rho_electrons"] / (Q_E * N_CRIT)
        label = r"$n_e / n_c$"
    elif "rho" in data:
        ne = -data["rho"] / (Q_E * N_CRIT)
        label = r"$-\rho / (e n_c)$"
    else:
        print("[Bunches] Neither `rho_electrons` nor `rho` found; skipping.")
        return

    x = meta["x"] / LAMBDA0
    y = meta["y"] / LAMBDA0
    dx_lam = meta["dx"] / LAMBDA0
    t_fs = meta["time"] * 1e15

    # Sample inner surfaces of the two wires (y = +-3.5*lambda_0, radius = 0.75*lambda_0)
    wire_mask_x = (x >= 10.0) & (x <= 35.0)
    upper_band = (y >= 2.2) & (y <= 3.0)
    lower_band = (y <= -2.2) & (y >= -3.0)

    line_up = ne[np.ix_(wire_mask_x, upper_band)].mean(axis=1)
    line_lo = ne[np.ix_(wire_mask_x, lower_band)].mean(axis=1)
    x_w = x[wire_mask_x]

    # Detrend for FFT & cross-correlation
    up_d = line_up - np.mean(line_up)
    lo_d = line_lo - np.mean(line_lo)
    freqs = np.fft.rfftfreq(x_w.size, d=dx_lam)  # cycles per lambda_0
    fft_up = np.abs(np.fft.rfft(up_d * np.hanning(up_d.size)))

    corr = correlate(up_d, lo_d, mode="full")
    lags = (np.arange(corr.size) - (up_d.size - 1)) * dx_lam
    lag_mask = np.abs(lags) <= 2.0

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
    im = axes[0, 0].pcolormesh(
        x, y, np.clip(ne.T, 0.0, 350.0), shading="auto", cmap="viridis"
    )
    axes[0, 0].set_xlabel(r"$x / \lambda_0$")
    axes[0, 0].set_ylabel(r"$y / \lambda_0$")
    axes[0, 0].set_title(rf"Electron density at $t = {t_fs:.2f}$ fs")
    fig.colorbar(im, ax=axes[0, 0], label=label)

    axes[0, 1].plot(x_w, line_up, label=r"Upper wire ($y \in [2.2, 3.0]\lambda_0$)")
    axes[0, 1].plot(
        x_w, line_lo, label=r"Lower wire ($y \in [-3.0, -2.2]\lambda_0$)", alpha=0.85
    )
    axes[0, 1].set_xlabel(r"$x / \lambda_0$")
    axes[0, 1].set_ylabel(label)
    axes[0, 1].set_title("Inner-surface density lineouts")
    axes[0, 1].legend()

    axes[1, 0].plot(freqs, fft_up, lw=1.4)
    axes[1, 0].axvline(1.0, color="r", ls="--", lw=1.0, label=r"$1/\lambda_0$")
    axes[1, 0].axvline(2.0, color="gray", ls=":", lw=1.0, label=r"$2/\lambda_0$")
    axes[1, 0].set_xlim(0.0, 4.0)
    axes[1, 0].set_xlabel(r"$k_x \lambda_0 / (2\pi)$")
    axes[1, 0].set_ylabel("FFT amplitude")
    axes[1, 0].set_title("Upper-wire bunching spectrum")
    axes[1, 0].legend()

    axes[1, 1].plot(lags[lag_mask], corr[lag_mask], lw=1.4)
    axes[1, 1].axvline(
        0.5, color="r", ls="--", lw=1.0, label=r"$\pm \lambda_0/2$ stagger"
    )
    axes[1, 1].axvline(-0.5, color="r", ls="--", lw=1.0)
    axes[1, 1].set_xlabel(r"Lag $\Delta x / \lambda_0$")
    axes[1, 1].set_ylabel("Cross-correlation")
    axes[1, 1].set_title("Upper vs. lower wire stagger")
    axes[1, 1].legend()

    out_path = out_dir / "bunch_spacing.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[Bunches] Saved {out_path} (from {pf.name}, t={t_fs:.2f} fs)")


def analyze_return_current_bz(run_dir: Path, out_dir: Path) -> None:
    files = _find_plotfiles(run_dir, "diag_fields")
    if not files:
        print("[B_z] No `diag_fields` plotfiles found; skipping.")
        return

    pf = files[-1]
    data, meta = read_amrex_plotfile_2d_slice(pf, field_names=["Ey", "Bz", "Ez", "By"])
    is_2d = meta["ndim"] == 2
    e_name, b_name, t_label = ("Ez", "By", "z") if is_2d else ("Ey", "Bz", "y")
    if e_name not in data or b_name not in data:
        print(f"[B_z] Missing `{e_name}` or `{b_name}` in plotfile; skipping.")
        return

    ey = data[e_name]
    bz = data[b_name]
    c_bz = C_LIGHT * bz
    x = meta["x"] / LAMBDA0
    y = meta["y"] / LAMBDA0
    t_fs = meta["time"] * 1e15

    # Normalize by relativistic reference field m_e * c * omega_0 / e
    e_norm = M_E * C_LIGHT * OMEGA0 / Q_E
    ey_n = ey / e_norm
    cbz_n = c_bz / e_norm

    wire_mask = (x >= 12.0) & (x <= 32.0)
    ey_prof = ey_n[wire_mask, :].mean(axis=0)
    cbz_prof = cbz_n[wire_mask, :].mean(axis=0)
    balance_prof = ey_prof - cbz_prof if not is_2d else ey_prof + cbz_prof

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), constrained_layout=True)
    im0 = axes[0].pcolormesh(x, y, cbz_n.T, shading="auto", cmap="RdBu_r")
    axes[0].set_xlabel(r"$x / \lambda_0$")
    axes[0].set_ylabel(rf"${t_label} / \lambda_0$")
    axes[0].set_title(rf"$c {b_name} / E_{{\rm norm}}$ at $t={t_fs:.2f}$ fs")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(x, y, ey_n.T, shading="auto", cmap="RdBu_r")
    axes[1].set_xlabel(r"$x / \lambda_0$")
    axes[1].set_ylabel(rf"${t_label} / \lambda_0$")
    axes[1].set_title(rf"${e_name} / E_{{\rm norm}}$ at $t={t_fs:.2f}$ fs")
    fig.colorbar(im1, ax=axes[1])

    sign_str = "+" if is_2d else "-"
    axes[2].plot(y, ey_prof, label=rf"$\langle {e_name} \rangle_x$")
    axes[2].plot(y, cbz_prof, label=rf"$\langle c {b_name} \rangle_x$")
    axes[2].plot(
        y,
        balance_prof,
        "k--",
        label=rf"$\langle {e_name} {sign_str} c {b_name} \rangle_x$",
    )
    axes[2].axhline(0.0, color="gray", lw=0.7)
    axes[2].set_xlabel(rf"${t_label} / \lambda_0$")
    axes[2].set_ylabel(r"Normalized field")
    axes[2].set_title(r"Transverse balance ($x \in [12, 32]\lambda_0$)")
    axes[2].legend(fontsize=8)

    out_path = out_dir / "return_current_bz.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[B_z] Saved {out_path} (from {pf.name}, t={t_fs:.2f} fs)")


def read_amrex_particle_spectrum(
    run_dir: Path,
    species: str = "electrons",
    n_bins: int = 160,
    e_max_mev: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Compute kinetic energy spectrum dN/dE [arb/MeV] directly from plotfile particles."""
    files = _find_plotfiles(run_dir, "diag_fields")
    if not files:
        return None
    pf = files[-1]
    part_dir = pf / species
    header_path = part_dir / "Header"
    if not header_path.exists():
        return None

    _, meta = read_amrex_plotfile_2d_slice(pf, field_names=[])
    sim_time = meta["time"]

    lines = [
        line.strip() for line in header_path.read_text().splitlines() if line.strip()
    ]
    ndim = int(lines[1])
    n_real = int(lines[2])
    var_names = lines[3 : 3 + n_real]
    idx = 3 + n_real
    n_int = int(lines[idx])
    idx += 1 + n_int
    # lines[idx] = is_checkpoint (ignored), n_part = total particles
    idx += 1
    n_part = int(lines[idx])
    if n_part <= 0:
        return None
    idx += 1
    # next line: next_id
    idx += 1
    # next line: n_lev (finest_level + 1)
    n_lev = int(lines[idx])
    idx += 1

    # Read Level_0 grid info: which_file, n_p, offset
    n_grids = int(lines[idx])
    idx += 1
    grid_entries = []
    for _ in range(n_grids):
        parts = lines[idx].split()
        idx += 1
        grid_entries.append((int(parts[0]), int(parts[1]), int(parts[2])))
    del n_lev

    stride = ndim + n_real  # float64 per particle in DATA_XXXXX
    i_w = ndim + var_names.index("weight")
    i_ux = ndim + var_names.index("momentum_x")
    i_uy = ndim + var_names.index("momentum_y")
    i_uz = ndim + var_names.index("momentum_z")

    # AMReX v2.0 double particle files: Level_0/DATA_XXXXX, per grid box:
    #   np_grid * uint64 (idcpu) followed by np_grid * (ndim + n_real) float64s (AoS)
    all_e: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    open_files: dict[int, BinaryIO] = {}
    try:
        for file_idx, np_grid, offset in grid_entries:
            if np_grid <= 0:
                continue
            if file_idx not in open_files:
                open_files[file_idx] = (
                    part_dir / "Level_0" / f"DATA_{file_idx:05d}"
                ).open("rb")
            fh = open_files[file_idx]
            fh.seek(offset + np_grid * 8)
            raw = np.fromfile(fh, dtype="<f8", count=np_grid * stride)
            if raw.size != np_grid * stride:
                continue
            arr = raw.reshape((np_grid, stride))
            # Plotfile particle momenta are stored in SI units (kg*m/s = m_e * gamma * v)
            ux = arr[:, i_ux] / (M_E * C_LIGHT)
            uy = arr[:, i_uy] / (M_E * C_LIGHT)
            uz = arr[:, i_uz] / (M_E * C_LIGHT)
            ekin_mev = (np.sqrt(1.0 + ux * ux + uy * uy + uz * uz) - 1.0) * 0.51099895
            all_e.append(ekin_mev)
            all_w.append(arr[:, i_w])
    finally:
        for fh in open_files.values():
            fh.close()

    if not all_e:
        return None
    e_arr = np.concatenate(all_e)
    w_arr = np.concatenate(all_w)
    e_cap = max(e_max_mev, float(np.percentile(e_arr, 99.99)) * 1.15)
    edges = np.linspace(0.0, e_cap, n_bins + 1)
    counts, _ = np.histogram(e_arr, bins=edges, weights=w_arr)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Normalize per MeV (and scale up for random_fraction=0.05 if known)
    de = edges[1] - edges[0]
    return centers, counts / de, sim_time


def fit_effective_temperature(
    bins: np.ndarray,
    counts: np.ndarray,
    e_lo: float = 15.0,
    e_hi: float = 70.0,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Fit exponential slope N(E) ~ A * exp(-E / kT_e) on [e_lo, e_hi] MeV."""
    mask = (bins >= e_lo) & (bins <= e_hi) & (counts > 0)
    if int(np.count_nonzero(mask)) < 4:
        return None
    x = bins[mask]
    y = np.log(counts[mask])
    slope, intercept = np.polyfit(x, y, 1)
    if slope >= 0:
        return None
    kt_mev = float(-1.0 / slope)
    e_fit = np.linspace(float(x[0]), float(x[-1]), 100)
    y_fit = np.exp(intercept + slope * e_fit)
    return kt_mev, e_fit, y_fit


def _load_particle_histogram(
    run_dir: Path, filename: str = "elec_spec.txt"
) -> tuple[np.ndarray, np.ndarray, float] | None:
    path = run_dir / "diags" / "reducedfiles" / filename
    if path.exists():
        header_line = ""
        data_lines: list[str] = []
        for line in path.read_text().splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                header_line = s
            else:
                data_lines.append(s)
        if data_lines:
            last = np.fromstring(data_lines[-1], sep=" ")
            if last.size >= 3:
                sim_time = float(last[1])
                counts = last[2:]
                if np.count_nonzero(counts > 0) > 1:
                    centers: list[float] = []
                    for tok in header_line.split():
                        m = re.search(r"bin\d+=(-?[0-9.eE+-]+)", tok)
                        if m:
                            centers.append(float(m.group(1)))
                    if len(centers) == counts.size:
                        bins = np.array(centers, dtype=np.float64)
                    else:
                        bins = np.linspace(0.5, 199.5, counts.size)
                    return bins, counts, sim_time
    return read_amrex_particle_spectrum(run_dir)


def _load_scalar_series(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    rows = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        vals = np.fromstring(s, sep=" ")
        if vals.size >= 3:
            rows.append(vals)
    if not rows:
        return None
    arr = np.vstack(rows)
    return arr[:, 1] * 1e15, arr[:, 2]  # time [fs], total energy [J]


def analyze_energy_spectrum(
    run_dir: Path, control_dir: Path | None, out_dir: Path
) -> None:
    spec = _load_particle_histogram(run_dir)
    fe = _load_scalar_series(run_dir / "diags" / "reducedfiles" / "field_energy.txt")
    pe = _load_scalar_series(run_dir / "diags" / "reducedfiles" / "part_energy.txt")

    if spec is None and fe is None and pe is None:
        print("[Spectrum] No reduced diagnostics found; skipping.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)

    if spec is not None:
        bins, counts, t_s = spec
        mask = counts > 0
        if np.any(mask):
            axes[0].semilogy(
                bins[mask],
                counts[mask],
                lw=1.6,
                label=f"Nanowire (t={t_s * 1e15:.1f} fs)",
            )
        else:
            axes[0].plot(
                bins,
                counts,
                lw=1.6,
                label=f"Nanowire (t={t_s * 1e15:.1f} fs, all zeros)",
            )
    if control_dir is not None:
        ctrl = _load_particle_histogram(control_dir)
        if ctrl is not None:
            c_bins, c_counts, c_t = ctrl
            c_mask = c_counts > 0
            if np.any(c_mask):
                axes[0].semilogy(
                    c_bins[c_mask],
                    c_counts[c_mask],
                    lw=1.6,
                    ls="--",
                    label=f"Flat foil (t={c_t * 1e15:.1f} fs)",
                )
            else:
                axes[0].plot(
                    c_bins,
                    c_counts,
                    lw=1.6,
                    ls="--",
                    label=f"Flat foil (t={c_t * 1e15:.1f} fs)",
                )
    axes[0].set_xlabel(r"Electron kinetic energy $\mathcal{E}$ [MeV]")
    axes[0].set_ylabel(r"$dN/d\mathcal{E}$ [arb. / bin]")
    axes[0].set_title("Electron energy spectrum")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    if fe is not None:
        axes[1].plot(fe[0], fe[1], label="Field energy [J]")
    if pe is not None:
        axes[1].plot(pe[0], pe[1], label="Particle energy [J]")
    if fe is not None and pe is not None and fe[0].shape == pe[0].shape:
        axes[1].plot(fe[0], fe[1] + pe[1], "k--", label="Total (field + particle)")
    axes[1].set_xlabel(r"$t$ [fs]")
    axes[1].set_ylabel("Energy [J/m or J]")
    axes[1].set_title("Energy evolution")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    out_path = out_dir / "energy_spectrum.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[Spectrum] Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze WarpX nanowire-target diagnostics"
    )
    parser.add_argument(
        "run_dir", type=Path, help="Path to WarpX run directory (contains diags/)"
    )
    parser.add_argument(
        "--control", type=Path, default=None, help="Optional flat-foil control run dir"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: <run_dir>/analysis)",
    )
    args = parser.parse_args()

    out_dir = args.out or (args.run_dir / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    analyze_fft_phase_velocity(args.run_dir, out_dir)
    analyze_bunch_spacing(args.run_dir, out_dir)
    analyze_return_current_bz(args.run_dir, out_dir)
    analyze_energy_spectrum(args.run_dir, args.control, out_dir)


if __name__ == "__main__":
    main()
