#!/usr/bin/env python3
"""Plot the OGLE I-band light curve against the best retained pilot sample."""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import site
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
CHAIN_DIR = ROOT / (
    "data/events/OGLE-2014-BLG-0124L/emcee_reparameterized"
)
for _site_path in [*site.getsitepackages(), site.getusersitepackages()]:
    if _site_path and _site_path not in sys.path:
        sys.path.append(_site_path)
sys.path.insert(0, str(BUILD))

MPL_CONFIG = Path(tempfile.gettempdir()) / "lcbinint-mplconfig"
MPL_CONFIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


INK = "#17212B"
MUTED = "#526171"
RULE = "#DCE3EA"
BLUE = "#0072B2"
ORANGE = "#D55E00"


def main() -> None:
    if not (CHAIN_DIR / "chain.npz").is_file():
        raise FileNotFoundError(f"pilot chain not found in {CHAIN_DIR}")

    # Reuse the exact data conversion, model setup, angle transform, and linear
    # flux fit used by the emcee runner. It also prioritizes and verifies build/.
    runner_path = Path(__file__).resolve().parent / "ogle2014_blg0124_emcee.py"
    runner = runpy.run_path(str(runner_path), run_name="lightcurve_plot_context")
    np_module = runner["np"]
    data_path = runner["DATA_PATH"]
    times, flux, flux_error, data_sha256 = runner["_load_data"]()
    table = runner["Table"].read(data_path, format="ascii.ipac")
    magnitude = np_module.asarray(table["RELATIVE_MAGNITUDE"], dtype=float)
    magnitude_error = np_module.asarray(table["MAGNITUDE_UNCERTAINTY"], dtype=float)
    if len(times) != 8369:
        raise ValueError(f"expected 8369 OGLE I-band points, got {len(times)}")

    summary_path = CHAIN_DIR / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["input"]["sha256"] != data_sha256:
        raise ValueError("chain summary and local photometry SHA-256 do not match")
    with np_module.load(CHAIN_DIR / "chain.npz", allow_pickle=False) as archive:
        chain_phi = np_module.asarray(archive["chain_phi"], dtype=float)
        log_prob = np_module.asarray(archive["log_prob"], dtype=float)

    burn = int(summary["sampler"]["burn_in_discarded"])
    retained_log_prob = log_prob[burn:]
    flat_index = int(np_module.argmax(retained_log_prob))
    step, walker = np_module.unravel_index(flat_index, retained_log_prob.shape)
    best = chain_phi[burn + step, walker]
    parameters = runner["_model_parameters"](best)

    native_path = Path(runner["lcbinint"]._native.__file__).resolve()
    build_dir = runner["BUILD"].resolve()
    if build_dir not in native_path.parents:
        raise RuntimeError(f"loaded non-local native library {native_path}")
    curve = runner["_native_curve"](
        float(summary["model"]["tol"]), float(summary["model"]["reltol"])
    )

    magnification = np_module.asarray(
        curve.magnification(times, parameters), dtype=float
    )
    source_and_blend, chi2, _ = runner["_linear_flux_stats"](
        magnification, flux, flux_error
    )
    if not np_module.isclose(
        chi2 / (len(times) - 2),
        summary["best_retained_sample"]["chi2_per_dof_at_best_geometry"],
        rtol=2e-7,
        atol=1e-6,
    ):
        raise AssertionError("re-evaluated best-sample chi-square does not match summary")
    if not np_module.all(np_module.isfinite(magnification)):
        raise ValueError("best-sample magnification contains non-finite values")

    zero_point = float(summary["model"]["flux_magnitude_zero_point"])
    source_flux, baseline_flux = (float(v) for v in source_and_blend)
    model_flux = (magnification - 1.0) * source_flux + baseline_flux
    if np_module.any(model_flux <= 0.0):
        raise ValueError("best-sample model produced non-positive flux")
    # Evaluate a dense grid for a smooth full-baseline model and a sharp peak zoom.
    full_grid = np_module.linspace(float(times.min()), float(times.max()), 1800)
    full_mag = np_module.asarray(
        curve.magnification(full_grid, parameters), dtype=float
    )
    full_flux = (full_mag - 1.0) * source_flux + baseline_flux
    if np_module.any(full_flux <= 0.0):
        raise ValueError("dense full-baseline model produced non-positive flux")
    full_model_mag = zero_point - 2.5 * np_module.log10(full_flux)
    peak_index = int(np_module.argmax(full_mag))
    model_peak_time = float(full_grid[peak_index])

    zoom_half_width = 15.0
    zoom_lo = model_peak_time - zoom_half_width
    zoom_hi = model_peak_time + zoom_half_width
    zoom_grid = np_module.linspace(zoom_lo, zoom_hi, 1200)
    zoom_a = np_module.asarray(
        curve.magnification(zoom_grid, parameters), dtype=float
    )
    zoom_flux = (zoom_a - 1.0) * source_flux + baseline_flux
    if np_module.any(zoom_flux <= 0.0):
        raise ValueError("dense peak model produced non-positive flux")
    zoom_model_mag = zero_point - 2.5 * np_module.log10(zoom_flux)

    zoom_mask = (times >= zoom_lo) & (times <= zoom_hi)
    zoom_order = np_module.flatnonzero(zoom_mask)
    zoom_order = zoom_order[np_module.argsort(times[zoom_order])]
    f_err = float(np_module.exp(best[9]))
    scaled_mag_error = magnitude_error * f_err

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
    fig, (ax_full, ax_zoom) = plt.subplots(
        2,
        1,
        figsize=(13.5, 9.2),
        gridspec_kw={"height_ratios": [0.95, 1.2]},
        facecolor="white",
    )
    for ax in (ax_full, ax_zoom):
        ax.set_facecolor("white")
        ax.grid(axis="y", color=RULE, linewidth=0.7, alpha=0.7)
        ax.set_axisbelow(True)

    # The dense full-baseline data are intentionally shown with large markers.
    ax_full.scatter(
        times,
        magnitude,
        s=25,
        color=BLUE,
        alpha=0.48,
        linewidths=0,
        rasterized=True,
        zorder=3,
    )
    ax_full.plot(
        full_grid,
        full_model_mag,
        color=ORANGE,
        linewidth=2.0,
        zorder=4,
    )
    ax_full.set_xlim(float(times.min()), float(times.max()))
    all_y = np_module.concatenate((magnitude, full_model_mag))
    full_low, full_high = np_module.quantile(all_y, [0.002, 0.998])
    full_pad = 0.05 * (full_high - full_low)
    ax_full.set_ylim(full_high + full_pad, full_low - full_pad)
    ax_full.set_title(
        "Full baseline — 8,369 OGLE-IV I-band measurements",
        loc="left",
        fontsize=11,
        color=INK,
        pad=7,
    )
    ax_full.set_ylabel("Relative magnitude [mag]")
    ax_full.tick_params(direction="in", top=True, right=True, labelsize=9)

    # Large markers and reported uncertainties make the peak data legible.
    ax_zoom.plot(
        zoom_grid,
        zoom_model_mag,
        color=ORANGE,
        linewidth=2.2,
        zorder=3,
    )
    ax_zoom.errorbar(
        times[zoom_order],
        magnitude[zoom_order],
        yerr=scaled_mag_error[zoom_order],
        fmt="o",
        markersize=6.2,
        markerfacecolor=BLUE,
        markeredgecolor="white",
        markeredgewidth=0.45,
        ecolor=MUTED,
        elinewidth=0.55,
        capsize=0,
        errorevery=2,
        alpha=0.88,
        zorder=4,
    )
    ax_zoom.set_xlim(zoom_lo, zoom_hi)
    zoom_y = np_module.concatenate((magnitude[zoom_order], zoom_model_mag))
    zoom_low, zoom_high = np_module.quantile(zoom_y, [0.002, 0.998])
    zoom_pad = max(0.05, 0.08 * (zoom_high - zoom_low))
    ax_zoom.set_ylim(zoom_high + zoom_pad, zoom_low - zoom_pad)
    ax_zoom.set_title(
        f"Peak detail — ±{zoom_half_width:.0f} d around model maximum "
        f"(HJD′ = {model_peak_time:.3f})",
        loc="left",
        fontsize=11,
        color=INK,
        pad=7,
    )
    ax_zoom.set_xlabel("HJD − 2,450,000 [days]")
    ax_zoom.set_ylabel("Relative magnitude [mag]")
    ax_zoom.tick_params(direction="in", top=True, right=True, labelsize=9)

    handles = [
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=BLUE,
            markeredgecolor="white", markersize=8, label="OGLE I-band data",
        ),
        Line2D([0], [0], color=ORANGE, linewidth=2.0, label="Pilot best-sample model"),
        Line2D([0], [0], color=MUTED, linewidth=0.7, label=f"Reported σmag × f_err ({f_err:.2f})"),
    ]
    ax_full.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5)

    chi2_per_dof = chi2 / (len(times) - 2)
    fig.suptitle(
        "OGLE-2014-BLG-0124 | OGLE-IV I-band light curve",
        x=0.075,
        y=0.985,
        ha="left",
        fontsize=15,
        color=INK,
        fontweight="semibold",
    )
    fig.text(
        0.077,
        0.951,
        (
            "PILOT — NOT CONVERGED   |   large markers show all 8,369 points; "
            f"best retained sample χ²/ν = {chi2_per_dof:.3f}"
        ),
        color=ORANGE,
        fontsize=9.2,
        fontweight="bold",
    )
    fig.text(
        0.077,
        0.928,
        "αlcbinint = −αUdalski; error bars use the best retained f_err and are not final uncertainty calibration.",
        color=MUTED,
        fontsize=8.4,
    )
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.08, top=0.90, hspace=0.26)

    out_png = CHAIN_DIR / "lightcurve_pilot.png"
    out_pdf = CHAIN_DIR / "lightcurve_pilot.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    plot_context = f"""# OGLE-2014-BLG-0124 light-curve plot

The figure shows all 8369 OGLE-IV I-band observations and the model generated
from the highest-log-probability retained sample of the emcee pilot chain. The
model uses the saved linear source and baseline flux fit. The lower panel is a
±{zoom_half_width:.0f}-day zoom around the maximum of the plotted sample model.

The sample has χ²/ν = {chi2_per_dof:.4f}, but the chain is not converged. The
displayed `f_err = {f_err:.4f}` comes from that best retained sample; zoom-panel
error bars are the reported magnitude uncertainties multiplied by this value.
Do not interpret the curve or error scaling as a final posterior fit.

The angle passed to `lcbinint` is `alpha_lcbinint = -alpha_Udalski`. The native
extension was loaded from `{native_path}`. Input data SHA-256:
`{data_sha256}`.

Reproduce with:

```bash
python3 -S tests/diagnostics/plot_ogle2014_blg0124_emcee_lightcurve.py
```
"""
    (CHAIN_DIR / "lightcurve_context.md").write_text(plot_context, encoding="utf-8")
    print(f"saved {out_png}")
    print(f"saved {out_pdf}")
    print(f"saved {CHAIN_DIR / 'lightcurve_context.md'}")
    print(f"points={len(times)}; zoom points={len(zoom_order)}; chi2/nu={chi2_per_dof:.4f}")


if __name__ == "__main__":
    main()
