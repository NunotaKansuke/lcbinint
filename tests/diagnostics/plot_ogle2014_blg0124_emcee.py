#!/usr/bin/env python3
"""Plot corner and trace diagnostics for the OGLE-2014-BLG-0124 emcee run."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHAIN_DIR = ROOT / "data/events/OGLE-2014-BLG-0124L/emcee_reparameterized"

# Keep Matplotlib's cache out of the user's read-only home directory.
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lcbinint-mplconfig")
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter


INK = "#17212B"
MUTED = "#526171"
RULE = "#DCE3EA"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"

LABELS = (
    r"$t_0 - 6836$ [d; HJD$'$]",
    r"$t_E$ [d]",
    r"$u_0$",
    r"$\log_{10} q$",
    r"$s$",
    r"$\alpha_{\rm Udalski}$ [deg]",
    r"$\log_{10} \rho$",
    r"$\pi_{E,N}$",
    r"$\pi_{E,E}$",
    r"$f_{\rm err}$",
)
RHO_INDEX = 6
RHO_LOG10_LOWER_BOUND = -5.0


def _physical_chain(chain_phi: np.ndarray) -> np.ndarray:
    """Transform stored natural-log/radian parameters into plotted units."""
    plotted = np.empty_like(chain_phi)
    plotted[:, :, 0] = chain_phi[:, :, 0] - 6836.0
    plotted[:, :, 1] = np.exp(chain_phi[:, :, 1])
    plotted[:, :, 2] = chain_phi[:, :, 2]
    plotted[:, :, 3] = chain_phi[:, :, 3] / np.log(10.0)
    plotted[:, :, 4] = np.exp(chain_phi[:, :, 4])
    plotted[:, :, 5] = np.rad2deg(chain_phi[:, :, 5])
    plotted[:, :, 6] = chain_phi[:, :, 6] / np.log(10.0)
    plotted[:, :, 7] = chain_phi[:, :, 7]
    plotted[:, :, 8] = chain_phi[:, :, 8]
    plotted[:, :, 9] = np.exp(chain_phi[:, :, 9])
    return plotted


def _hdr_threshold(density: np.ndarray, enclosed_mass: float) -> float:
    ordered = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(ordered)
    index = min(int(np.searchsorted(cumulative, enclosed_mass)), len(ordered) - 1)
    return float(ordered[index])


def _plot_corner(samples: np.ndarray, summary: dict, output_dir: Path) -> Path:
    n_steps, n_walkers, n_dim = samples.shape
    flattened = samples.reshape(-1, n_dim)
    lower = np.min(flattened, axis=0)
    upper = np.max(flattened, axis=0)
    span = np.maximum(upper - lower, 1e-12)
    ranges = np.column_stack((lower - 0.045 * span, upper + 0.045 * span))
    ranges[RHO_INDEX, 0] = min(ranges[RHO_INDEX, 0], -5.10)

    fig, axes = plt.subplots(
        n_dim,
        n_dim,
        figsize=(17.2, 17.2),
        squeeze=False,
        facecolor="white",
    )
    for row in range(n_dim):
        for col in range(n_dim):
            ax = axes[row, col]
            ax.set_facecolor("white")
            ax.tick_params(
                direction="in",
                top=True,
                right=True,
                length=2.5,
                width=0.65,
                labelsize=6.5,
                colors=INK,
            )
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
            if row < col:
                ax.set_axis_off()
                continue
            if row == col:
                values = flattened[:, col]
                ax.hist(
                    values,
                    bins=38,
                    range=tuple(ranges[col]),
                    density=True,
                    color=BLUE,
                    edgecolor="white",
                    linewidth=0.25,
                    alpha=0.83,
                )
                ax.axvline(
                    np.median(values), color=ORANGE, linewidth=1.0, linestyle="-"
                )
            else:
                x = flattened[:, col]
                y = flattened[:, row]
                hist, x_edges, y_edges = np.histogram2d(
                    x,
                    y,
                    bins=38,
                    range=[tuple(ranges[col]), tuple(ranges[row])],
                )
                density = gaussian_filter(hist.T.astype(float), sigma=0.75)
                if density.sum() > 0.0:
                    density /= density.sum()
                    level_95 = _hdr_threshold(density, 0.95)
                    level_68 = _hdr_threshold(density, 0.68)
                    levels = sorted((level_95, level_68))
                    if levels[0] < levels[1] and levels[1] < density.max():
                        ax.contour(
                            0.5 * (x_edges[:-1] + x_edges[1:]),
                            0.5 * (y_edges[:-1] + y_edges[1:]),
                            density,
                            levels=levels,
                            colors=[BLUE, ORANGE],
                            linewidths=[0.9, 1.45],
                            linestyles=["--", "-"],
                        )
                if col == RHO_INDEX:
                    ax.axvline(
                        RHO_LOG10_LOWER_BOUND,
                        color=ORANGE,
                        linewidth=0.8,
                        linestyle=":",
                    )
                if row == RHO_INDEX:
                    ax.axhline(
                        RHO_LOG10_LOWER_BOUND,
                        color=ORANGE,
                        linewidth=0.8,
                        linestyle=":",
                    )

            ax.set_xlim(ranges[col])
            if row != col:
                ax.set_ylim(ranges[row])
            ax.spines[:].set_color(RULE)
            ax.spines[:].set_linewidth(0.65)
            if row == n_dim - 1:
                ax.set_xlabel(LABELS[col], fontsize=8.2, color=INK, labelpad=5)
            else:
                ax.tick_params(labelbottom=False)
            if col == 0 and row > 0:
                ax.set_ylabel(LABELS[row], fontsize=8.2, color=INK, labelpad=5)
            else:
                ax.tick_params(labelleft=False)
            if row == col:
                ax.tick_params(labelleft=False)

    sampler = summary["sampler"]
    tau = sampler.get("autocorrelation_time_steps") or {}
    tau_max = max(tau.values()) if tau else float("nan")
    ratio = sampler.get("retained_steps_over_max_tau")
    fig.suptitle(
        "OGLE-2014-BLG-0124 | emcee corner diagnostic",
        x=0.105,
        y=0.988,
        ha="left",
        fontsize=15,
        color=INK,
        fontweight="semibold",
    )
    fig.text(
        0.108,
        0.963,
        (
            f"PILOT — NOT CONVERGED   |   {n_walkers} walkers × {n_steps} retained steps; "
            f"max τ = {tau_max:.1f}; retained/max τ = {ratio:.1f}"
        ),
        color=ORANGE,
        fontsize=9.2,
        fontweight="bold",
    )
    fig.text(
        0.108,
        0.944,
        "Pooled post-burn samples; empirical 68% (orange) and 95% (blue) density contours. "
        "log10(rho) reaches its lower prior bound −5.",
        color=MUTED,
        fontsize=8.2,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=ORANGE, lw=1.45, label="68% sample HDR"),
            Line2D([0], [0], color=BLUE, lw=0.9, ls="--", label="95% sample HDR"),
            Line2D([0], [0], color=ORANGE, lw=0.8, ls=":", label=r"$\log_{10}\rho=-5$ prior edge"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.976, 0.984),
        frameon=False,
        fontsize=7.4,
        ncol=1,
    )
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.11, top=0.925, wspace=0.045, hspace=0.045)
    fig.text(
        0.145,
        0.035,
        "Contours summarize this finite pilot chain only; they are not converged posterior credible regions.",
        color=MUTED,
        fontsize=8,
    )

    png = output_dir / "corner_pilot.png"
    pdf = output_dir / "corner_pilot.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png


def _plot_trace(full_chain: np.ndarray, burn: int, summary: dict, output_dir: Path) -> Path:
    plotted = _physical_chain(full_chain)
    n_steps, n_walkers, n_dim = plotted.shape
    fig, axes = plt.subplots(
        5,
        2,
        figsize=(14.5, 11.2),
        sharex=True,
        squeeze=False,
        facecolor="white",
    )
    steps = np.arange(n_steps)
    for index, ax in enumerate(axes.ravel()):
        ax.axvspan(-0.5, burn - 0.5, color=ORANGE, alpha=0.10, zorder=0)
        for walker in range(n_walkers):
            ax.plot(
                steps,
                plotted[:, walker, index],
                color=BLUE,
                linewidth=0.55,
                alpha=0.22,
                rasterized=True,
            )
        ax.axvline(burn - 0.5, color=ORANGE, linestyle="--", linewidth=0.9)
        if index == RHO_INDEX:
            ax.axhline(
                RHO_LOG10_LOWER_BOUND,
                color=ORANGE,
                linestyle=":",
                linewidth=1.0,
            )
        ax.set_ylabel(LABELS[index], fontsize=8.5, color=INK)
        ax.tick_params(direction="in", top=True, right=True, labelsize=7, colors=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.spines[:].set_color(RULE)
        ax.spines[:].set_linewidth(0.7)
    for ax in axes[-1, :]:
        ax.set_xlabel("emcee step", fontsize=8.5, color=INK)

    sampler = summary["sampler"]
    tau = sampler.get("autocorrelation_time_steps") or {}
    tau_max = max(tau.values()) if tau else float("nan")
    fig.suptitle(
        "OGLE-2014-BLG-0124 | walker traces",
        x=0.09,
        y=0.99,
        ha="left",
        fontsize=14,
        color=INK,
        fontweight="semibold",
    )
    fig.text(
        0.09,
        0.962,
        f"PILOT — NOT CONVERGED   |   orange shading: discarded first {burn} steps; max τ = {tau_max:.1f}",
        color=ORANGE,
        fontsize=9,
        fontweight="bold",
    )
    fig.text(
        0.09,
        0.035,
        r"Each blue line is one walker; $\log_{10}\rho=-5$ is the lower prior edge.",
        color=MUTED,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.09, top=0.925, wspace=0.25, hspace=0.18)

    png = output_dir / "trace_pilot.png"
    pdf = output_dir / "trace_pilot.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain-dir", type=Path, default=DEFAULT_CHAIN_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.chain_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    chain_path = args.chain_dir / "chain.npz"
    summary_path = args.chain_dir / "summary.json"
    if not chain_path.is_file() or not summary_path.is_file():
        parser.error(f"expected chain.npz and summary.json under {args.chain_dir}")

    with np.load(chain_path, allow_pickle=False) as archive:
        chain_phi = np.asarray(archive["chain_phi"], dtype=float)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    burn = int(summary["sampler"]["burn_in_discarded"])
    if chain_phi.ndim != 3 or chain_phi.shape[2] != len(LABELS):
        raise ValueError(f"unexpected chain shape {chain_phi.shape}")
    if not 0 <= burn < chain_phi.shape[0]:
        raise ValueError(f"invalid burn-in value {burn}")
    if not np.all(np.isfinite(chain_phi)):
        raise ValueError("chain contains non-finite parameter values")

    post_chain = _physical_chain(chain_phi[burn:])
    corner = _plot_corner(post_chain, summary, output_dir)
    trace = _plot_trace(chain_phi, burn, summary, output_dir)

    context = f"""# OGLE-2014-BLG-0124 emcee pilot plots

These plots are diagnostic views of `{chain_path.name}`. They use all 24 walkers
after discarding the first {burn} of {chain_phi.shape[0]} steps ({post_chain.shape[0] * post_chain.shape[1]:,} stored walker states).
The walkers are correlated, so that count is not an independent sample count.

The run is **not converged**: the retained length is {summary['sampler']['retained_steps']} steps per walker, while the estimated maximum integrated autocorrelation time is {max(summary['sampler']['autocorrelation_time_steps'].values()):.1f} steps. In addition, `log10(rho)` reaches the lower prior boundary at -5. These figures must not be read as final posterior constraints.

The corner contours are smoothed empirical highest-density contours at 68% and
95% of the plotted pilot-chain points. The orange dotted line marks the lower
`log10(rho)` prior edge. The trace figure shows all steps and shades the discarded
burn-in.

Input photometry: 8369 OGLE-IV I-band points, SHA-256
`{summary['input']['sha256']}`. Sampling and model details are in
[`summary.json`](summary.json).

Reproduce with:

```bash
python3 tests/diagnostics/plot_ogle2014_blg0124_emcee.py
```
"""
    (output_dir / "plot_context.md").write_text(context, encoding="utf-8")
    print(f"saved {corner}")
    print(f"saved {trace}")
    print(f"saved {output_dir / 'plot_context.md'}")


if __name__ == "__main__":
    main()
