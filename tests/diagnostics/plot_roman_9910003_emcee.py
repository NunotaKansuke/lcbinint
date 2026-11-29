#!/usr/bin/env python3
"""Plot posterior, trace, and Roman injection-recovery diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import site
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
DEFAULT_EVENT_ID = 9910003
EVENT_ID = DEFAULT_EVENT_ID
EVENT_DIR = ROOT / f"data/events/roman-{EVENT_ID}"
DATA_PATH = EVENT_DIR / f"{EVENT_ID}.dat"
RAW_PATH = EVENT_DIR / f"{EVENT_ID}.all.lc"
TRUTH_PATH = EVENT_DIR / "truth.json"
DEFAULT_CHAIN_DIR = EVENT_DIR / "emcee_fixed_errors"


def _configure_event(event_id: int) -> None:
    global EVENT_ID, EVENT_DIR, DATA_PATH, RAW_PATH, TRUTH_PATH, DEFAULT_CHAIN_DIR
    EVENT_ID = int(event_id)
    EVENT_DIR = ROOT / f"data/events/roman-{EVENT_ID}"
    DATA_PATH = EVENT_DIR / f"{EVENT_ID}.dat"
    RAW_PATH = EVENT_DIR / f"{EVENT_ID}.all.lc"
    TRUTH_PATH = EVENT_DIR / "truth.json"
    DEFAULT_CHAIN_DIR = EVENT_DIR / "emcee_fixed_errors"

for _site_path in [*site.getsitepackages(), site.getusersitepackages()]:
    if _site_path and _site_path not in sys.path:
        sys.path.append(_site_path)
sys.path.insert(0, str(BUILD))

import numpy as np

MPL_CONFIG = Path(tempfile.gettempdir()) / "lcbinint-mplconfig"
MPL_CONFIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))
os.environ.setdefault(
    "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "lcbinint-xdg-cache")
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter

import lcbinint

INK = "#17212B"
MUTED = "#526171"
RULE = "#DCE3EA"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
GOLD = "#E69F00"

LABELS = (
    r"$t_0$ [simulation day]",
    r"$t_E$ [day]",
    r"$u_{0,\rm lcbinint}$",
    r"$\log_{10}q$",
    r"$s$",
    r"$\alpha_{\rm lcbinint}$ [deg]",
    r"$\log_{10}\rho$",
)


def _hdr_threshold(density: np.ndarray, enclosed_mass: float) -> float:
    ordered = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(ordered)
    index = min(int(np.searchsorted(cumulative, enclosed_mass)), len(ordered) - 1)
    return float(ordered[index])


def _ranges(samples: np.ndarray) -> np.ndarray:
    lower, upper = np.quantile(samples, [0.002, 0.998], axis=0)
    span = np.maximum(upper - lower, 1.0e-10)
    return np.column_stack((lower - 0.08 * span, upper + 0.08 * span))


def _plot_corner(
    samples: np.ndarray,
    truth: np.ndarray,
    summary: dict[str, object],
    output_dir: Path,
) -> Path:
    n_steps, n_walkers, n_dim = samples.shape
    flattened = samples.reshape(-1, n_dim)
    ranges = _ranges(flattened)
    fig, axes = plt.subplots(
        n_dim,
        n_dim,
        figsize=(17.8, 17.8),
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
                    bins=40,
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
                ax.axvline(truth[col], color=GREEN, linewidth=1.0, linestyle="--")
            else:
                x = flattened[:, col]
                y = flattened[:, row]
                hist, x_edges, y_edges = np.histogram2d(
                    x,
                    y,
                    bins=40,
                    range=[tuple(ranges[col]), tuple(ranges[row])],
                )
                density = gaussian_filter(hist.T.astype(float), sigma=0.8)
                if density.sum() > 0.0:
                    density /= density.sum()
                    level_95 = _hdr_threshold(density, 0.95)
                    level_68 = _hdr_threshold(density, 0.68)
                    levels = sorted((level_95, level_68))
                    if levels[0] < levels[1] < density.max():
                        ax.contour(
                            0.5 * (x_edges[:-1] + x_edges[1:]),
                            0.5 * (y_edges[:-1] + y_edges[1:]),
                            density,
                            levels=levels,
                            colors=[BLUE, ORANGE],
                            linewidths=[0.9, 1.45],
                            linestyles=["--", "-"],
                        )
                ax.axvline(truth[col], color=GREEN, linewidth=0.65, linestyle="--")
                ax.axhline(truth[row], color=GREEN, linewidth=0.65, linestyle="--")

            ax.set_xlim(ranges[col])
            if row != col:
                ax.set_ylim(ranges[row])
            ax.spines[:].set_color(RULE)
            ax.spines[:].set_linewidth(0.65)
            if row == n_dim - 1:
                ax.set_xlabel(LABELS[col], fontsize=8.1, color=INK, labelpad=5)
            else:
                ax.tick_params(labelbottom=False)
            if col == 0 and row > 0:
                ax.set_ylabel(LABELS[row], fontsize=8.1, color=INK, labelpad=5)
            else:
                ax.tick_params(labelleft=False)
            if row == col:
                ax.tick_params(labelleft=False)

    sampler = summary["sampler"]
    tau = sampler.get("autocorrelation_time_steps") or {}
    tau_max = max(tau.values()) if tau else float("nan")
    ratio = sampler.get("retained_steps_over_max_tau")
    accepted = sampler["mean_acceptance_fraction"]
    state = (
        "50τ criterion met"
        if sampler["converged_by_50_tau_rule"]
        else "PILOT — chain too short"
    )
    fig.suptitle(
        f"Roman simulated event {EVENT_ID} | emcee injection recovery",
        x=0.105,
        y=0.989,
        ha="left",
        fontsize=14.5,
        color=INK,
        fontweight="semibold",
    )
    fig.text(
        0.108,
        0.965,
        (
            f"{state}   |   {n_walkers} walkers × {n_steps} retained steps; "
            f"max τ = {tau_max:.1f}; retained/max τ = {ratio if ratio is not None else float('nan'):.1f}; "
            f"acceptance = {accepted:.3f}"
        ),
        color=ORANGE if not sampler["converged_by_50_tau_rule"] else GREEN,
        fontsize=8.8,
        fontweight="bold",
    )
    fig.text(
        0.108,
        0.947,
        (
            "Green dashed lines mark injected truth after the GULLS-to-lcbinint "
            "coordinate conversion. This ensemble starts near that solution."
        ),
        color=MUTED,
        fontsize=8.0,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=ORANGE, lw=1.4, label="68% sample HDR"),
            Line2D([0], [0], color=BLUE, lw=0.9, ls="--", label="95% sample HDR"),
            Line2D([0], [0], color=GREEN, lw=1.0, ls="--", label="Injected truth"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.986),
        frameon=False,
        fontsize=7.5,
    )
    fig.subplots_adjust(
        left=0.145, right=0.985, bottom=0.105, top=0.925, wspace=0.045, hspace=0.045
    )
    fig.text(
        0.145,
        0.03,
        "Contours summarize this stored chain; their posterior interpretation depends on the convergence diagnostics above.",
        color=MUTED,
        fontsize=7.8,
    )

    png = output_dir / "corner.png"
    pdf = output_dir / "corner.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png


def _plot_trace(
    samples: np.ndarray,
    burn: int,
    truth: np.ndarray,
    summary: dict[str, object],
    output_dir: Path,
) -> Path:
    n_steps, n_walkers, _ = samples.shape
    fig, axes = plt.subplots(
        4,
        2,
        figsize=(14.4, 10.5),
        sharex=True,
        squeeze=False,
        facecolor="white",
    )
    steps = np.arange(n_steps)
    for index, ax in enumerate(axes.ravel()):
        if index >= len(LABELS):
            ax.set_axis_off()
            continue
        ax.axvspan(-0.5, burn - 0.5, color=ORANGE, alpha=0.10, zorder=0)
        for walker in range(n_walkers):
            ax.plot(
                steps,
                samples[:, walker, index],
                color=BLUE,
                linewidth=0.55,
                alpha=0.22,
                rasterized=True,
            )
        ax.axvline(burn - 0.5, color=ORANGE, linestyle="--", linewidth=0.8)
        ax.axhline(truth[index], color=GREEN, linestyle=":", linewidth=0.9)
        ax.set_ylabel(LABELS[index], fontsize=8.1, color=INK)
        ax.tick_params(direction="in", top=True, right=True, labelsize=7, colors=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.spines[:].set_color(RULE)
        ax.spines[:].set_linewidth(0.7)
    for ax in axes[-1, :]:
        ax.set_xlabel("emcee step", fontsize=8.5)

    sampler = summary["sampler"]
    ratio = sampler.get("retained_steps_over_max_tau")
    ratio_text = "n/a" if ratio is None else f"{ratio:.1f}"
    fig.suptitle(
        f"Roman {EVENT_ID} | walker traces",
        x=0.08,
        y=0.99,
        ha="left",
        fontsize=14,
        color=INK,
        fontweight="semibold",
    )
    fig.text(
        0.083,
        0.957,
        (
            f"{n_walkers} walkers × {n_steps} steps; burn-in shaded; "
            f"retained/max τ = {ratio_text}"
        ),
        color=ORANGE if not sampler["converged_by_50_tau_rule"] else GREEN,
        fontsize=8.8,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=BLUE, lw=1.0, alpha=0.6, label="Walker"),
            Line2D([0], [0], color=GREEN, lw=1.0, ls=":", label="Injected truth"),
            Line2D([0], [0], color=ORANGE, lw=1.0, ls="--", label="Burn boundary"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.984),
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(
        left=0.12, right=0.985, bottom=0.08, top=0.92, hspace=0.08, wspace=0.25
    )

    png = output_dir / "trace.png"
    pdf = output_dir / "trace.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png


def _make_curve(
    tol: float,
    reltol: float,
    source_bins: int | None = None,
    inverse_ray_grid: str = "auto",
):
    return lcbinint.LightCurve(
        model=lcbinint.Model(parallax=False),
        options=lcbinint.Options(
            coordinates="vbm",
            source_bins=source_bins,
            inverse_ray_grid=inverse_ray_grid,
            tol=tol,
            reltol=reltol,
        ),
        limb_darkening=lcbinint.LimbDarkening.linear(0.0),
    )


def _plot_lightcurve(
    chain_dir: Path,
    summary: dict[str, object],
    truth: dict[str, object],
    data: np.ndarray,
    output_dir: Path,
) -> Path:
    times, flux, flux_error = data.T
    best = summary["best_retained_sample"]
    p = best["parameters"]
    parameters = {
        "t0": p["t0_day"],
        "tE": p["tE_days"],
        "u0": p["u0_lcbinint"],
        "q": p["q"],
        "s": p["s"],
        "alpha": np.deg2rad(p["alpha_lcbinint_deg"]),
        "rho": p["rho"],
    }
    truth_alpha_deg = (180.0 - float(truth["alpha_deg"])) % 360.0
    if truth_alpha_deg >= 180.0:
        truth_alpha_deg -= 360.0
    truth_parameters = {
        "t0": float(truth["t0_day"]),
        "tE": float(truth["tE_days"]),
        "u0": -float(truth["u0"]),
        "q": float(truth["planet_q"]),
        "s": float(truth["planet_s"]),
        "alpha": float(np.deg2rad(truth_alpha_deg)),
        "rho": float(truth["rho"]),
    }
    model = summary["model"]
    curve = _make_curve(
        float(model["tol"]),
        float(model["reltol"]),
        model.get("source_bins"),
        model.get("inverse_ray_grid", "auto"),
    )
    magnification = np.asarray(curve.magnification(times, parameters), dtype=float)
    truth_magnification = np.asarray(
        curve.magnification(times, truth_parameters), dtype=float
    )
    fs = float(best["Fs"])
    fbase = float(best["Fbase"])
    truth_fit = summary["truth_curve_validation"]
    truth_fs = float(truth_fit["truth_fit_Fs"])
    truth_fbase = float(truth_fit["truth_fit_Fbase"])
    error_scale = float(model["flux_error_scale"])
    model_flux = fs * (magnification - 1.0) + fbase
    truth_model_flux = truth_fs * (truth_magnification - 1.0) + truth_fbase
    residual = (flux - model_flux) / (flux_error * error_scale)
    truth_residual = (flux - truth_model_flux) / (flux_error * error_scale)
    if not np.all(np.isfinite(model_flux + truth_model_flux + residual + truth_residual)):
        raise ValueError("best-sample/truth model or normalized residual is non-finite")

    peak_truth = float(truth["truth_peak_time_day"])
    event_center = float(p["t0_day"])
    event_half_width = 30.0
    event_lo = event_center - event_half_width
    event_hi = event_center + event_half_width
    event_window = (times >= event_lo) & (times <= event_hi)
    anomaly_half_width = 1.0
    anomaly_lo = peak_truth - anomaly_half_width
    anomaly_hi = peak_truth + anomaly_half_width
    anomaly_window = (times >= anomaly_lo) & (times <= anomaly_hi)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": INK,
            "axes.edgecolor": RULE,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "mathtext.fontset": "stix",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax_full, ax_zoom, ax_resid) = plt.subplots(
        3,
        1,
        figsize=(13.5, 11.0),
        gridspec_kw={"height_ratios": [0.85, 1.25, 0.70]},
        sharex=False,
        facecolor="white",
    )
    for ax in (ax_full, ax_zoom, ax_resid):
        ax.set_facecolor("white")
        ax.grid(axis="y", color=RULE, linewidth=0.7, alpha=0.7)
        ax.set_axisbelow(True)

    ax_full.scatter(
        times[event_window],
        flux[event_window],
        s=8,
        color=BLUE,
        alpha=0.28,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )
    event_indices = np.flatnonzero(event_window)
    breaks = np.flatnonzero(np.diff(times[event_indices]) > 2.0) + 1
    for indices in np.split(event_indices, breaks):
        if len(indices) > 1:
            ax_full.plot(
                times[indices],
                model_flux[indices],
                color=ORANGE,
                linewidth=1.55,
                zorder=3,
            )
            ax_full.plot(
                times[indices],
                truth_model_flux[indices],
                color=GREEN,
                linewidth=1.35,
                linestyle="--",
                zorder=4,
            )
    ax_full.set_xlim(event_lo, event_hi)
    event_y = np.concatenate((flux[event_window], model_flux[event_window]))
    event_span = max(float(np.ptp(event_y)), 1.0)
    ax_full.set_ylim(
        float(np.min(event_y) - 0.04 * event_span),
        float(np.max(event_y) + 0.04 * event_span),
    )
    ax_full.set_title(
        f"Roman F146 event window — ±{event_half_width:.0f} d around fitted t0; "
        f"{int(event_window.sum()):,} data points",
        loc="left",
        fontsize=10.5,
        color=INK,
        pad=6,
    )
    ax_full.set_ylabel("Normalized observed flux")
    ax_full.tick_params(direction="in", top=True, right=True, labelsize=8.5)

    ax_zoom.plot(
        times[anomaly_window],
        model_flux[anomaly_window],
        color=ORANGE,
        linewidth=1.8,
        zorder=3,
    )
    ax_zoom.plot(
        times[anomaly_window],
        truth_model_flux[anomaly_window],
        color=GREEN,
        linewidth=1.55,
        linestyle="--",
        zorder=4,
    )
    ax_zoom.scatter(
        times[anomaly_window],
        flux[anomaly_window],
        s=22,
        color=BLUE,
        alpha=0.42,
        linewidths=0,
        rasterized=True,
        zorder=4,
    )
    ax_zoom.axvline(peak_truth, color=GOLD, linestyle=":", linewidth=1.2, zorder=2)
    ax_zoom.set_xlim(anomaly_lo, anomaly_hi)
    anomaly_y = np.concatenate((flux[anomaly_window], model_flux[anomaly_window]))
    y_span = max(float(np.ptp(anomaly_y)), 1.0)
    ax_zoom.set_ylim(
        float(np.min(anomaly_y) - 0.04 * y_span),
        float(np.max(anomaly_y) + 0.04 * y_span),
    )
    ax_zoom.set_title(
        f"Anomaly detail — ±{anomaly_half_width:.1f} d around the GULLS truth peak; "
        f"{int(anomaly_window.sum()):,} data points",
        loc="left",
        fontsize=10.5,
        color=INK,
        pad=6,
    )
    ax_zoom.set_ylabel("Normalized observed flux")
    ax_zoom.tick_params(direction="in", top=True, right=True, labelsize=8.5)

    ax_resid.axhspan(-1.0, 1.0, color=GREEN, alpha=0.08, zorder=0)
    ax_resid.axhline(0.0, color=MUTED, linewidth=0.8, zorder=1)
    ax_resid.scatter(
        times[anomaly_window],
        residual[anomaly_window],
        s=14,
        color=BLUE,
        alpha=0.42,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )
    ax_resid.scatter(
        times[anomaly_window],
        truth_residual[anomaly_window],
        s=23,
        marker="x",
        color=GREEN,
        alpha=0.68,
        linewidths=0.85,
        rasterized=True,
        zorder=3,
    )
    ax_resid.axhline(1.0, color=RULE, linewidth=0.7, linestyle=":")
    ax_resid.axhline(-1.0, color=RULE, linewidth=0.7, linestyle=":")
    ax_resid.set_xlim(anomaly_lo, anomaly_hi)
    ax_resid.set_ylim(-4.5, 4.5)
    ax_resid.set_xlabel("GULLS simulation day")
    ax_resid.set_ylabel(r"Residual / ($f_{\rm err}\sigma$)")
    ax_resid.tick_params(direction="in", top=True, right=True, labelsize=8.5)
    ax_resid.legend(
        handles=[
            Line2D(
                [0], [0], marker="o", color=BLUE, linestyle="none", label="Best-fit residual"
            ),
            Line2D(
                [0], [0], marker="x", color=GREEN, linestyle="none", label="Truth residual"
            ),
        ],
        loc="upper right",
        frameon=False,
        fontsize=7.8,
    )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=BLUE,
            markersize=7,
            label="GULLS observed flux",
        ),
        Line2D(
            [0], [0], color=ORANGE, linewidth=1.8, label="Best retained lcbinint model"
        ),
        Line2D(
            [0],
            [0],
            color=GREEN,
            linewidth=1.35,
            linestyle="--",
            label="Injected-truth lcbinint model",
        ),
        Line2D(
            [0],
            [0],
            color=GOLD,
            linewidth=1.2,
            linestyle=":",
            label="GULLS truth peak time",
        ),
    ]
    ax_full.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.0)
    sampler = summary["sampler"]
    ratio = sampler.get("retained_steps_over_max_tau")
    ratio_text = "n/a" if ratio is None else f"{ratio:.1f}"
    truth_chi2 = float(summary["truth_curve_validation"]["truth_fit_chi2"])
    best_chi2 = float(best["chi2"])
    delta_chi2 = truth_chi2 - best_chi2
    fig.suptitle(
        f"Roman simulated event {EVENT_ID} | lcbinint injection recovery",
        x=0.075,
        y=0.985,
        ha="left",
        fontsize=14.5,
        color=INK,
        fontweight="semibold",
    )
    fig.text(
        0.077,
        0.955,
        (
            f"χ²_best = {best_chi2:,.2f}   |   χ²_truth = {truth_chi2:,.2f}   |   "
            f"Δχ² (truth − best) = {delta_chi2:+.2f}"
        ),
        color=ORANGE if not sampler["converged_by_50_tau_rule"] else GREEN,
        fontsize=8.9,
        fontweight="bold",
    )
    fig.text(
        0.077,
        0.936,
        (
            f"χ²/ν_best = {best['chi2_per_dof']:.3f}   |   "
            f"σ scale = {error_scale:.1f} fixed   |   Fs = {fs:.4f}   |   "
            f"Fbase = {fbase:.4f}   |   retained/max τ = {ratio_text}"
        ),
        color=MUTED,
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.07, top=0.90, hspace=0.27)

    png = output_dir / "lightcurve.png"
    pdf = output_dir / "lightcurve.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-id", type=int, default=DEFAULT_EVENT_ID)
    parser.add_argument("--chain-dir", type=Path)
    args = parser.parse_args()
    _configure_event(args.event_id)
    if args.chain_dir is None:
        args.chain_dir = DEFAULT_CHAIN_DIR
    chain_dir = args.chain_dir.resolve()
    output_dir = chain_dir
    summary_path = chain_dir / "summary.json"
    chain_path = chain_dir / "chain.npz"
    if not summary_path.is_file() or not chain_path.is_file():
        raise FileNotFoundError(
            f"completed chain artifacts are missing under {chain_dir}"
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    data = np.loadtxt(DATA_PATH, comments="#")
    with np.load(chain_path, allow_pickle=False) as archive:
        plotted = np.asarray(archive["plotted_chain"], dtype=float)
        plotted_truth = np.asarray(archive["plotted_truth"], dtype=float)
    burn = int(summary["sampler"]["burn_in_discarded"])
    if plotted.ndim != 3 or plotted.shape[2] != len(LABELS):
        raise ValueError(f"unexpected plotted chain shape {plotted.shape}")
    if burn >= plotted.shape[0]:
        raise ValueError("burn-in removes every stored emcee step")

    output_dir.mkdir(parents=True, exist_ok=True)
    corner_path = _plot_corner(plotted[burn:], plotted_truth, summary, output_dir)
    trace_path = _plot_trace(plotted, burn, plotted_truth, summary, output_dir)
    lightcurve_path = _plot_lightcurve(chain_dir, summary, truth, data, output_dir)
    plot_context = f"""# Roman {EVENT_ID} emcee figures

- Dataset: {DATA_PATH}
- Prepared-data SHA-256: {summary["input"]["sha256"]}
- Raw GULLS SHA-256: {summary["input"]["raw_gulls_sha256"]}
- Fitted chain: {chain_path}
- Sampler: {summary["sampler"]["walkers"]} walkers × {summary["sampler"]["steps"]} steps; burn-in {burn}
- Convergence diagnostic: retained/max τ = {summary["sampler"]["retained_steps_over_max_tau"]}
- Flux-error scale: fixed at {summary["model"]["flux_error_scale"]}; supplied per-point errors are used as-is
- Finite-source settings: tol={summary["model"]["tol"]}, reltol={summary["model"]["reltol"]}, source_bins={summary["model"].get("source_bins")}, grid={summary["model"].get("inverse_ray_grid", "auto")}
- lcbinint coordinates: u0 = −u0_GULLS and alpha = 180° − alpha_GULLS
- The lightcurve overlays the best retained sample with the injected-truth geometry; truth-curve source and baseline fluxes are profiled at truth.
- The corner and trace are finite-chain diagnostics. The lightcurve uses the original 23,104 observed points.
"""
    (output_dir / "plot_context.md").write_text(plot_context, encoding="utf-8")
    print(f"corner: {corner_path}")
    print(f"trace: {trace_path}")
    print(f"lightcurve: {lightcurve_path}")


if __name__ == "__main__":
    main()
