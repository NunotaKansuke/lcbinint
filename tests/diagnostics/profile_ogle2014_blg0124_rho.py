#!/usr/bin/env python3
"""Compute a conditional rho profile for the OGLE-2014-BLG-0124 pilot."""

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
CHAIN_DIR = ROOT / "data/events/OGLE-2014-BLG-0124L/emcee_reparameterized"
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
from matplotlib.ticker import MaxNLocator


INK = "#17212B"
MUTED = "#526171"
RULE = "#DCE3EA"
BLUE = "#0072B2"
ORANGE = "#D55E00"
RHO_LOWER = 1.0e-5


def main() -> None:
    runner_path = Path(__file__).resolve().parent / "ogle2014_blg0124_emcee.py"
    runner = runpy.run_path(str(runner_path), run_name="rho_profile_context")
    np = runner["np"]
    summary_path = CHAIN_DIR / "summary.json"
    chain_path = CHAIN_DIR / "chain.npz"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with np.load(chain_path, allow_pickle=False) as archive:
        chain_phi = np.asarray(archive["chain_phi"], dtype=float)
        log_prob = np.asarray(archive["log_prob"], dtype=float)

    burn = int(summary["sampler"]["burn_in_discarded"])
    retained_log_prob = log_prob[burn:]
    best_flat_index = int(np.argmax(retained_log_prob))
    step, walker = np.unravel_index(best_flat_index, retained_log_prob.shape)
    best = chain_phi[burn + step, walker].copy()

    times, flux, flux_error, data_sha256 = runner["_load_data"]()
    if data_sha256 != summary["input"]["sha256"]:
        raise ValueError("photometry SHA-256 does not match the chain summary")
    nu = len(times) - 2
    curve = runner["_native_curve"](
        float(summary["model"]["tol"]), float(summary["model"]["reltol"])
    )
    fixed_parameters = runner["_model_parameters"](best)

    # Include the lower prior edge and the best retained sample exactly.
    rho_grid = np.unique(
        np.concatenate((np.logspace(-5.0, -2.7, 25), [float(np.exp(best[6]))]))
    )
    rows = []
    for rho in rho_grid:
        varied = best.copy()
        varied[6] = np.log(rho)
        parameters = runner["_model_parameters"](varied)
        magnification = np.asarray(
            curve.magnification(times, parameters), dtype=float
        )
        _, chi2, logdet = runner["_linear_flux_stats"](
            magnification, flux, flux_error
        )
        rows.append(
            {
                "rho": float(rho),
                "log10_rho": float(np.log10(rho)),
                "chi2_per_dof": float(chi2 / nu),
                "f_err_conditional_rms": float(np.sqrt(chi2 / nu)),
                # This is the same geometry term as the native marginalized
                # likelihood: flux and log-flat f_err have been integrated out.
                "log_marginal_likelihood": float(
                    -0.5 * nu * np.log(chi2) - 0.5 * logdet
                ),
            }
        )
    best_profile_loglike = max(row["log_marginal_likelihood"] for row in rows)
    for row in rows:
        row["delta_log_marginal_likelihood"] = (
            row["log_marginal_likelihood"] - best_profile_loglike
        )

    profile = {
        "chain_dir": str(CHAIN_DIR),
        "input_sha256": data_sha256,
        "chain_source_best_sample_step_zero_based": int(burn + step),
        "chain_source_best_sample_walker_zero_based": int(walker),
        "best_sample_rho": float(np.exp(best[6])),
        "fixed_non_rho_parameters": fixed_parameters,
        "method": (
            "Conditional one-dimensional profile: hold all non-rho nonlinear "
            "parameters at the best retained sample; refit linear source and "
            "baseline fluxes at each rho; analytically marginalize the "
            "log-flat f_err likelihood term. This is not a marginalized rho posterior."
        ),
        "rows": rows,
    }
    json_path = CHAIN_DIR / "rho_profile.json"
    json_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n")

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
    x = np.asarray([row["log10_rho"] for row in rows])
    delta = np.asarray([row["delta_log_marginal_likelihood"] for row in rows])
    rho_best = float(np.exp(best[6]))
    best_x = float(np.log10(rho_best))
    lower_delta = float(rows[0]["delta_log_marginal_likelihood"])

    fig, ax = plt.subplots(figsize=(8.8, 5.5), facecolor="white")
    ax.set_facecolor("white")
    ax.grid(color=RULE, linewidth=0.75, alpha=0.8)
    ax.set_axisbelow(True)
    ax.plot(x, delta, color=BLUE, marker="o", markersize=5.5, linewidth=1.8)
    ax.axhline(0.0, color=INK, linewidth=0.8, alpha=0.55)
    ax.axvline(-5.0, color=ORANGE, linestyle=":", linewidth=1.6)
    ax.axvline(best_x, color=ORANGE, linestyle="--", linewidth=1.3)
    ax.scatter([best_x], [0.0], s=68, color=ORANGE, edgecolor="white", zorder=4)
    ax.set_xlabel(r"$\log_{10}\rho$  (all other nonlinear parameters fixed)")
    ax.set_ylabel(r"$\Delta\log\,p(\mathrm{data}\mid\rho,\theta_{\ne\rho})$")
    ax.set_xlim(-5.1, max(-2.6, float(x.max()) + 0.1))
    ax.set_ylim(min(-30.0, float(delta.min()) - 2.0), 2.5)
    ax.tick_params(direction="in", top=True, right=True)
    ax.spines[:].set_color(RULE)
    ax.spines[:].set_linewidth(0.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    ax.annotate(
        f"prior lower bound\n$\\rho=10^{{-5}}$\n$\\Delta\\log p={lower_delta:.1f}$",
        xy=(-5.0, lower_delta),
        xytext=(-4.72, lower_delta + 5.0),
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.0},
        color=ORANGE,
        fontsize=9,
    )
    ax.annotate(
        f"best retained sample\n$\\rho={rho_best:.2g}$",
        xy=(best_x, 0.0),
        xytext=(best_x - 0.72, -7.0),
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.0},
        color=INK,
        fontsize=9,
    )
    fig.suptitle(
        "OGLE-2014-BLG-0124 | conditional rho profile",
        x=0.10,
        y=0.985,
        ha="left",
        fontsize=14,
        color=INK,
        fontweight="semibold",
    )
    fig.text(
        0.102,
        0.945,
        "One-parameter slice through the pilot best sample; not a marginalized posterior.",
        color=ORANGE,
        fontsize=9,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.13, top=0.90)
    png_path = CHAIN_DIR / "rho_profile_pilot.png"
    pdf_path = CHAIN_DIR / "rho_profile_pilot.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    context = f"""# Conditional rho profile

At each plotted `rho`, all other nonlinear parameters are fixed at the best
retained sample (`rho = {rho_best:.7g}` before the scan). Source and baseline
fluxes are refit linearly, and the same log-flat `f_err` likelihood is
analytically marginalized. The prior lower edge `rho = {RHO_LOWER:.0e}` is
{lower_delta:.2f} log-likelihood units below the best point on this conditional
slice.

This is **not** the marginal posterior for `rho`: other parameters are not
re-optimized or integrated out, and the emcee chain is not converged. It shows
that the best light-curve fit itself does not prefer the lower-bound radius
when the remaining parameters are held fixed; the corner-plot lower-bound
samples are consistent with the chain's unresolved joint exploration; they do
not establish posterior support for the prior boundary.

Reproduce with:

```bash
python3 -S tests/diagnostics/profile_ogle2014_blg0124_rho.py
```
"""
    context_path = CHAIN_DIR / "rho_profile_context.md"
    context_path.write_text(context, encoding="utf-8")
    print(f"saved {json_path}")
    print(f"saved {png_path}")
    print(f"saved {pdf_path}")
    print(f"saved {context_path}")
    print(f"rho_best={rho_best:.7g}; delta_loglike_at_lower_bound={lower_delta:.4f}")


if __name__ == "__main__":
    main()
