#!/usr/bin/env python3
"""Paper-inspired figures for the WarpX quasi-2D3V periodic microwire DLA runs.

Generates two publication-style figures in `<run_dir>/analysis/`:
  1. `paper_fig1_reproduction.png`:
     - (a) T = 41.3 fs, (b) T = 82.6 fs, (c) T = 93.0 fs: electron density n_e/n_c
       (white -> gold -> dark olive, log scale) with subtle grey backing-foil shading
       and translucent crimson |E_y| laser pulse overlay inside the wire channel.
     - (d) Log-scale electron kinetic energy spectrum dN/dE comparing Microwire array
       (red) vs. Flat foil control (black).
  2. `paper_fig2_dla_zoom.png`:
     - Top: Zoomed log10(n_e/n_c) at T ~ 82.6 fs with red/blue translucent E_y overlay
       and vertical lambda_0/2 guide lines highlighting the lambda_0 bunch periodicity
       and lambda_0/2 stagger between opposite wires.
     - Bottom: Return-current magnetic field c B_z / E_norm (RdBu_r) showing opposite
       polarity on upper vs. lower wire inner surfaces.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_diagnostics import (
    C_LIGHT,
    LAMBDA0,
    M_E,
    N_CRIT,
    OMEGA0,
    Q_E,
    _find_plotfiles,
    _load_particle_histogram,
    fit_effective_temperature,
    read_amrex_plotfile_2d_slice,
)

E_NORM = M_E * C_LIGHT * OMEGA0 / Q_E

# White -> pale yellow -> gold -> dark olive (echoes Fig. 1 of the paper)
GOLD_CMAP = LinearSegmentedColormap.from_list(
    "paper_gold",
    [
        (0.00, (1.00, 1.00, 1.00)),
        (0.18, (0.96, 0.93, 0.72)),
        (0.45, (0.88, 0.78, 0.25)),
        (0.75, (0.72, 0.62, 0.14)),
        (1.00, (0.42, 0.36, 0.08)),
    ],
)


def _load_ne_ey_bz(
    pf: Path,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str, str, str
]:
    data, meta = read_amrex_plotfile_2d_slice(
        pf, field_names=["rho_electrons", "rho", "Ey", "Bz", "Ez", "By"]
    )
    is_2d = meta["ndim"] == 2
    e_name, b_name, t_label = ("Ez", "By", "z") if is_2d else ("Ey", "Bz", "y")
    if "rho_electrons" in data:
        ne = -data["rho_electrons"] / (Q_E * N_CRIT)
    else:
        ne = -data["rho"] / (Q_E * N_CRIT)
    e_n = data[e_name] / E_NORM
    cb_n = C_LIGHT * data[b_name] / E_NORM
    x = meta["x"] / LAMBDA0
    y = meta["y"] / LAMBDA0
    t_fs = meta["time"] * 1e15
    return x, y, ne, e_n, cb_n, t_fs, e_name, b_name, t_label


def _make_crimson_overlay(
    ey_n: np.ndarray, max_alpha: float = 0.78, threshold: float = 0.10
) -> np.ndarray:
    """Create RGBA crimson-red overlay proportional to |E_y| above threshold."""
    abs_ey = np.abs(ey_n)
    peak = float(np.max(abs_ey))
    if peak <= 0.0:
        return np.zeros((*ey_n.shape, 4), dtype=np.float32)
    frac = abs_ey / peak
    alpha = (
        np.clip((frac - threshold) / (1.0 - threshold), 0.0, 1.0) ** 0.85 * max_alpha
    )
    rgba = np.zeros((*ey_n.shape, 4), dtype=np.float32)
    rgba[..., 0] = 0.78  # crimson R
    rgba[..., 1] = 0.06  # crimson G
    rgba[..., 2] = 0.08  # crimson B
    rgba[..., 3] = alpha
    return rgba


def _make_bipolar_ey_overlay(
    ey_n: np.ndarray, max_alpha: float = 0.55, threshold: float = 0.12
) -> np.ndarray:
    """Create RGBA red (+E_y) / blue (-E_y) overlay to show optical phase."""
    abs_ey = np.abs(ey_n)
    peak = float(np.max(abs_ey))
    if peak <= 0.0:
        return np.zeros((*ey_n.shape, 4), dtype=np.float32)
    frac = abs_ey / peak
    alpha = np.clip((frac - threshold) / (1.0 - threshold), 0.0, 1.0) ** 0.9 * max_alpha
    rgba = np.zeros((*ey_n.shape, 4), dtype=np.float32)
    pos = ey_n >= 0
    rgba[pos, 0] = 0.85
    rgba[pos, 1] = 0.12
    rgba[pos, 2] = 0.12
    rgba[~pos, 0] = 0.12
    rgba[~pos, 1] = 0.32
    rgba[~pos, 2] = 0.85
    rgba[..., 3] = alpha
    return rgba


def _pick_closest_snapshots(files: list[Path], targets_fs: list[float]) -> list[Path]:
    """Select plotfiles closest to target times (in fs), preserving unique order."""
    meta_list: list[tuple[Path, float]] = []
    for pf in files:
        _, meta = read_amrex_plotfile_2d_slice(pf, field_names=[])
        meta_list.append((pf, meta["time"] * 1e15))
    chosen: list[Path] = []
    for t_tgt in targets_fs:
        best_pf, _ = min(meta_list, key=lambda pair: abs(pair[1] - t_tgt))
        if best_pf not in chosen:
            chosen.append(best_pf)
    return chosen


def plot_fig1_reproduction(
    run_dir: Path, control_dir: Path | None, out_dir: Path
) -> None:
    files = _find_plotfiles(run_dir, "diag_fields")
    if not files:
        print("[Paper Fig 1] No `diag_fields` snapshots found; skipping.")
        return
    nonzero_files = files[1:] if len(files) >= 4 else files
    selected = _pick_closest_snapshots(nonzero_files, [30.0, 60.0, 93.0])

    fig = plt.figure(figsize=(12.6, 8.8))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[0.07, 1.0, 1.0],
        hspace=0.34,
        wspace=0.22,
        left=0.07,
        right=0.97,
        top=0.95,
        bottom=0.08,
    )
    cax = fig.add_subplot(gs[0, :])
    panel_axes = [
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[2, 0]),
    ]
    ax_spec = fig.add_subplot(gs[2, 1])
    panel_labels = ["(a)", "(b)", "(c)"]

    last_im = None
    for idx, pf in enumerate(selected):
        ax = panel_axes[idx]
        x, y, ne, ey_n, _, t_fs, _, _, t_label = _load_ne_ey_bz(pf)

        # Subtle grey backing foil region (x in [35, 40]*lambda_0)
        ax.add_patch(
            Rectangle(
                (35.0, -10.0),
                5.0,
                20.0,
                facecolor="#c8ccd0",
                edgecolor="#8f959b",
                linewidth=0.8,
                alpha=0.55,
                zorder=0,
            )
        )

        # Electron density (gold microwires + pulled bunches)
        ne_plot = np.clip(ne.T, 0.2, 300.0)
        extent = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
        last_im = ax.imshow(
            ne_plot,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap=GOLD_CMAP,
            norm=LogNorm(vmin=0.2, vmax=300.0),
            interpolation="bilinear",
            zorder=1,
        )

        # Translucent crimson laser pulse overlay |E_y|
        ey_rgba = _make_crimson_overlay(ey_n.T, max_alpha=0.78, threshold=0.10)
        ax.imshow(
            ey_rgba,
            origin="lower",
            extent=extent,
            aspect="auto",
            interpolation="bilinear",
            zorder=2,
        )

        ax.set_xlim(5.0, 45.0)
        ax.set_ylim(-10.0, 10.0)
        ax.set_xlabel(r"$x / \lambda_0$")
        ax.set_ylabel(rf"${t_label} / \lambda_0$")
        ax.set_title(
            rf"{panel_labels[idx]}  $T = {t_fs:.1f}$ fs", fontweight="bold", loc="left"
        )

        if idx == 0:
            # Propagation (+x) and polarization arrows
            ax.annotate(
                "",
                xy=(19.5, 0.0),
                xytext=(13.5, 0.0),
                arrowprops={"arrowstyle": "->", "color": "black", "lw": 2.0},
                zorder=4,
            )
            ax.text(
                16.5, 0.7, r"$\mathbf{k}$", fontsize=10, ha="center", fontweight="bold"
            )
            ax.annotate(
                "",
                xy=(7.5, 2.8),
                xytext=(7.5, -2.8),
                arrowprops={"arrowstyle": "<->", "color": "black", "lw": 1.6},
                zorder=4,
            )
            ax.text(
                8.2,
                0.0,
                rf"$\mathbf{{E}}_{t_label}$",
                fontsize=9.5,
                va="center",
                fontweight="bold",
            )

    # Hide any unused panel if fewer than 3 snapshots
    for idx in range(len(selected), 3):
        panel_axes[idx].axis("off")

    if last_im is not None:
        cbar = fig.colorbar(last_im, cax=cax, orientation="horizontal")
        cbar.set_label(r"Electron density $n_e / n_c$ (log scale)")
        cbar.ax.xaxis.set_label_position("top")
        cbar.ax.xaxis.tick_top()

    # Panel (d): Electron energy spectrum comparison
    nw_spec = _load_particle_histogram(run_dir)
    if nw_spec is not None:
        bins, counts, t_s = nw_spec
        mask = counts > 0
        if np.any(mask):
            ax_spec.semilogy(
                bins[mask],
                counts[mask],
                color="#d62728",
                lw=2.0,
                label=rf"Microwire array ($T={t_s * 1e15:.1f}$ fs)",
            )
            fit = fit_effective_temperature(bins, counts, e_lo=15.0, e_hi=75.0)
            if fit is not None:
                kt_mev, e_fit, y_fit = fit
                ax_spec.semilogy(
                    e_fit,
                    y_fit,
                    color="#1f4e9f",
                    ls="--",
                    lw=1.8,
                    label=rf"Fit: $kT_e \approx {kt_mev:.1f}$ MeV",
                )
            e_max_nw = float(bins[mask][-1])
            ax_spec.axvline(e_max_nw, color="#d62728", ls=":", lw=1.0, alpha=0.7)

    if control_dir is not None:
        fl_spec = _load_particle_histogram(control_dir)
        if fl_spec is not None:
            cbins, ccounts, ct_s = fl_spec
            cmask = ccounts > 0
            if np.any(cmask):
                ax_spec.semilogy(
                    cbins[cmask],
                    ccounts[cmask],
                    color="black",
                    lw=2.0,
                    label=rf"Flat foil ($T={ct_s * 1e15:.1f}$ fs)",
                )
                e_max_fl = float(cbins[cmask][-1])
                ax_spec.axvline(e_max_fl, color="black", ls=":", lw=1.0, alpha=0.6)
                ax_spec.text(
                    e_max_fl,
                    float(np.max(ccounts[cmask])) * 0.08,
                    rf" {e_max_fl:.0f} MeV",
                    color="black",
                    fontsize=8.5,
                    rotation=90,
                    va="bottom",
                    ha="right",
                )

    ax_spec.set_xlabel(r"Electron kinetic energy $\mathcal{E}$ [MeV]")
    ax_spec.set_ylabel(r"$dN / d\mathcal{E}$ [arb. / MeV]")
    ax_spec.set_title("(d)  Electron energy spectrum", fontweight="bold", loc="left")
    ax_spec.set_xlim(left=0.0)
    ax_spec.grid(True, which="both", alpha=0.25)
    ax_spec.legend(frameon=True, fontsize=9.5)

    out_path = out_dir / "paper_fig1_reproduction.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Paper Fig 1] Saved {out_path}")


def plot_fig2_dla_zoom(run_dir: Path, out_dir: Path) -> None:
    files = _find_plotfiles(run_dir, "diag_fields")
    if not files:
        print("[Paper Fig 2] No `diag_fields` snapshots found; skipping.")
        return

    # Prefer the ~60 fs snapshot (laser & bunch train filling the channel)
    pf = _pick_closest_snapshots(files, [60.0])[0]
    x, y, ne, ey_n, cbz_n, t_fs, e_name, b_name, t_label = _load_ne_ey_bz(pf)

    x_lo, x_hi = 12.0, 34.0
    y_lo, y_hi = -5.5, 5.5
    extent = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))

    fig, axes = plt.subplots(
        2, 1, figsize=(12.0, 6.8), sharex=True, constrained_layout=True
    )

    # Top panel: zoomed log10(n_e/n_c) + bipolar E_y overlay + lambda_0/2 guide lines
    ne_plot = np.clip(ne.T, 0.2, 300.0)
    im0 = axes[0].imshow(
        ne_plot,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=GOLD_CMAP,
        norm=LogNorm(vmin=0.2, vmax=300.0),
        interpolation="bilinear",
        zorder=1,
    )
    ey_rgba = _make_bipolar_ey_overlay(ey_n.T, max_alpha=0.52, threshold=0.12)
    axes[0].imshow(
        ey_rgba,
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="bilinear",
        zorder=2,
    )
    for xg in np.arange(x_lo, x_hi + 0.01, 0.5):
        ls = "-" if abs(xg - round(xg)) < 1e-6 else "--"
        alpha = 0.24 if ls == "-" else 0.14
        axes[0].axvline(xg, color="k", ls=ls, lw=0.6, alpha=alpha, zorder=3)
    axes[0].set_ylim(y_lo, y_hi)
    axes[0].set_ylabel(rf"${t_label} / \lambda_0$")
    axes[0].set_title(
        rf"DLA Electron Bunching ($\lambda_0$ spacing, $\lambda_0/2$ stagger) & ${e_name}$ phase — $T = {t_fs:.1f}$ fs",
        fontweight="bold",
        loc="left",
    )
    fig.colorbar(im0, ax=axes[0], label=r"$n_e / n_c$ (log)")

    # Bottom panel: return-current magnetic field c B_z / E_norm
    mask_x = (x >= x_lo) & (x <= x_hi)
    mask_y = (y >= y_lo) & (y <= y_hi)
    vlim = float(np.percentile(np.abs(cbz_n[np.ix_(mask_x, mask_y)]), 99.5))
    vlim = max(vlim, 1.0)
    im1 = axes[1].imshow(
        cbz_n.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim),
        interpolation="bilinear",
        zorder=1,
    )
    # Mark wire boundaries
    for yc in (-3.5, 3.5):
        axes[1].axhline(yc - 0.75, color="k", ls=":", lw=0.8, alpha=0.6)
        axes[1].axhline(yc + 0.75, color="k", ls=":", lw=0.8, alpha=0.6)
    axes[1].set_xlim(x_lo, x_hi)
    axes[1].set_ylim(y_lo, y_hi)
    axes[1].set_xlabel(r"$x / \lambda_0$")
    axes[1].set_ylabel(rf"${t_label} / \lambda_0$")
    axes[1].set_title(
        rf"Return-current magnetic field $c {b_name} / E_{{\rm norm}}$ — $T = {t_fs:.1f}$ fs",
        fontweight="bold",
        loc="left",
    )
    fig.colorbar(im1, ax=axes[1], label=rf"$c {b_name} / E_{{\rm norm}}$")

    out_path = out_dir / "paper_fig2_dla_zoom.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Paper Fig 2] Saved {out_path}")


def plot_fig3_sweep(sweep_items: list[tuple[str, Path]], out_dir: Path) -> None:
    if not sweep_items:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "black"]

    for idx, (label, rdir) in enumerate(sweep_items):
        color = "black" if "foil" in label.lower() else colors[idx % (len(colors) - 1)]
        spec_all = _load_particle_histogram(rdir, "elec_spec.txt")
        if spec_all is not None:
            bins, counts, _ = spec_all
            mask = counts > 0
            fit = fit_effective_temperature(bins, counts, e_lo=15.0, e_hi=75.0)
            lbl = label
            if fit is not None and "foil" not in label.lower():
                lbl += rf" ($kT_e \approx {fit[0]:.1f}$ MeV)"
            if np.any(mask):
                axes[0].semilogy(
                    bins[mask], counts[mask], color=color, lw=1.9, label=lbl
                )
                if fit is not None and "foil" not in label.lower():
                    axes[0].semilogy(
                        fit[1], fit[2], color=color, ls="--", lw=1.0, alpha=0.65
                    )
        spec_fwd = _load_particle_histogram(rdir, "elec_spec_fwd.txt")
        if spec_fwd is not None:
            fb, fc, _ = spec_fwd
            fmask = fc > 0
            if np.any(fmask):
                axes[1].semilogy(fb[fmask], fc[fmask], color=color, lw=1.9, label=label)

    for ax, title in zip(
        axes,
        [
            "All electrons (vs. paper Fig. 1d)",
            "Forward electrons $p_x > 0$ (vs. Fig. 3)",
        ],
        strict=True,
    ):
        ax.set_xlabel(r"Electron kinetic energy $\mathcal{E}$ [MeV]")
        ax.set_ylabel(r"$dN / d\mathcal{E}$ [arb. / MeV]")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0.0, 150.0)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8.8)

    out_path = out_dir / "paper_fig3_2d_sweep.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[Paper Fig 3] Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create paper-inspired plots from WarpX runs"
    )
    parser.add_argument("run_dir", type=Path, help="Nanowire run directory")
    parser.add_argument(
        "--control", type=Path, default=None, help="Flat-foil control run directory"
    )
    parser.add_argument(
        "--sweep",
        nargs="*",
        default=[],
        help="Optional label=path pairs for sweep figure",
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

    plot_fig1_reproduction(args.run_dir, args.control, out_dir)
    plot_fig2_dla_zoom(args.run_dir, out_dir)
    if args.sweep:
        sweep_items: list[tuple[str, Path]] = []
        for item in args.sweep:
            label, path_str = item.split("=", 1)
            sweep_items.append((label, Path(path_str)))
        plot_fig3_sweep(sweep_items, out_dir)


if __name__ == "__main__":
    main()
