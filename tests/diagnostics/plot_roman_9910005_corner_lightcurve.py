#!/usr/bin/env python3
"""Combine the default corner plot with a finely sampled event light curve."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVENT_DIR = ROOT / "data/events/roman-9910005"
NATIVE_DIR_DEFAULT = EVENT_DIR / "emcee_warmup"
VBM_DIR_DEFAULT = EVENT_DIR / "emcee_vbm"
OUTPUT_DIR_DEFAULT = EVENT_DIR / "emcee_engine_compare"

# Reuse the snapshot and model conventions from the final light-curve
# diagnostic.  The plotting module is imported only for its pure helpers; its
# ``main`` function is not executed on import.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_roman_9910005_best_lightcurve import (  # noqa: E402
    _best_sample,
    _linear_flux_fit,
    _model_parameters,
    _native_magnification,
    _truth_parameters,
    _vbm_magnification,
)
from plot_roman_9910005_engine_compare import (  # noqa: E402
    PLOT_LABELS,
    _corner_samples,
    _load_chain,
    _truth_values,
)


LINEAR_Q_RHO_LABELS = (
    r"$t_0$ [day]",
    r"$t_E$ [day]",
    r"$u_0$",
    r"$q$",
    r"$s$",
    r"$\alpha$ [deg]",
    r"$\rho$",
)

ALL_LOG_LABELS = (
    r"$t_0$ [day]",
    r"$\log_{10}(t_E/\mathrm{day})$",
    r"$u_0$",
    r"$\log_{10}q$",
    r"$\log_{10}s$",
    r"$\alpha$ [deg]",
    r"$\log_{10}\rho$",
)


def _corner_scale_samples(samples: np.ndarray, scale: str) -> np.ndarray:
    """Convert display coordinates while preserving the chain."""

    if scale == "log":
        return samples
    if scale != "linear":
        if scale != "all-log":
            raise ValueError(f"unsupported q/rho display scale: {scale}")
        converted = np.array(samples, dtype=float, copy=True)
        converted[..., 1] = np.log10(converted[..., 1])
        converted[..., 4] = np.log10(converted[..., 4])
        return converted
    converted = np.array(samples, dtype=float, copy=True)
    converted[..., 3] = np.power(10.0, converted[..., 3])
    converted[..., 6] = np.power(10.0, converted[..., 6])
    return converted


def _native_curve(config: dict[str, object]):
    """Build an un-warmed native curve for the independent display grid."""

    import lcbinint

    return lcbinint.LightCurve(
        model=lcbinint.Model(parallax=False),
        options=lcbinint.Options(
            coordinates="vbm",
            source_bins=config.get("source_bins"),
            inverse_ray_grid=config.get("inverse_ray_grid", "auto"),
            tol=float(config.get("tol", 1.0e-3)),
            reltol=float(config.get("reltol", 1.0e-3)),
        ),
        limb_darkening=lcbinint.LimbDarkening.linear(0.0),
    )


def _native_grid_magnification(
    times: np.ndarray,
    parameters: dict[str, float],
    config: dict[str, object],
) -> np.ndarray:
    """Evaluate native magnification on a new grid, never on data epochs."""

    return np.asarray(_native_curve(config).magnification(times, parameters), dtype=float)


def _model_grid(t0: float, half_width: float, n_points: int) -> np.ndarray:
    """Return midpoint samples of a uniform grid over the event window."""

    if n_points < 2:
        raise ValueError("model grid needs at least two points")
    lower = t0 - half_width
    width = 2.0 * half_width
    spacing = width / n_points
    # Midpoints keep the display grid independent of the observed epochs and
    # avoid silently reusing the first/last data time as a model sample.
    return lower + (np.arange(n_points, dtype=float) + 0.5) * spacing


def _source_mag_f146(path: Path) -> float:
    """Read the simulated Roman F146 source magnitude from the GULLS header."""

    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#Sourcemag:"):
                values = [float(value) for value in line.split(":", 1)[1].split()]
                if len(values) < 2 or not np.isfinite(values[1]):
                    break
                return float(values[1])
    raise ValueError(f"missing F146 source magnitude in {path}")


def _f146_magnitude(
    flux: np.ndarray, source_flux: float, source_magnitude: float
) -> np.ndarray:
    """Convert fitted normalized flux to the simulated F146 magnitude scale."""

    values = np.asarray(flux, dtype=float)
    if source_flux <= 0.0 or not np.isfinite(source_flux):
        raise ValueError("source flux must be finite and positive")
    if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("F146 magnitude conversion requires positive finite flux")
    return source_magnitude - 2.5 * np.log10(values / source_flux)


def _plot_corner_with_lightcurve(
    native_samples: np.ndarray,
    vbm_samples: np.ndarray,
    truth_corner: np.ndarray,
    corner_labels: tuple[str, ...],
    model_grid: np.ndarray,
    data_times: np.ndarray,
    data_magnitude: np.ndarray,
    native_model_magnitude: np.ndarray,
    caustic_branches: list[tuple[np.ndarray, np.ndarray]],
    trajectory_x: np.ndarray,
    trajectory_y: np.ndarray,
    plot_center: float,
    output_path: Path,
    pdf_output_path: Path | None = None,
) -> None:
    import corner
    import matplotlib.pyplot as plt

    red = "#d62728"
    blue = "#1f77b4"
    gray = "#4d5359"

    # Keep corner.corner's geometry and default rendering, while making the
    # labels readable at paper scale.
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )

    # Keep corner.corner's default layout and rendering.  Passing the same
    # figure is the supported way to overplot the second posterior.
    figure = corner.corner(
        native_samples,
        labels=corner_labels,
        color=red,
        truths=truth_corner,
        truth_color="black",
    )
    corner.corner(vbm_samples, color=blue, fig=figure)
    for axis in figure.axes:
        axis.xaxis.label.set_size(16)
        axis.yaxis.label.set_size(16)
        # Keep the enlarged labels clear of the tick labels at the outer edge
        # of the corner grid, especially for the t_0 panel.
        axis.xaxis.labelpad = 11
        axis.yaxis.labelpad = 11
        axis.tick_params(axis="both", which="major", labelsize=11)

    # The upper-right triangle is intentionally unused by corner.corner.  A
    # white, functional inset occupies that space without changing any corner
    # axes or adding a decorative title.
    lightcurve_axis = figure.add_axes(
        # Match the reference composition: a compact, golden-ratio-like panel
        # in the upper-right blank triangle, with enough clearance above the
        # corner grid's middle rows.
        [0.54, 0.68, 0.40, 0.24],
        facecolor="white",
        zorder=20,
    )
    lightcurve_axis.scatter(
        data_times - plot_center,
        data_magnitude,
        s=16.0,
        color=gray,
        alpha=0.82,
        linewidths=0.0,
        rasterized=True,
        zorder=6,
    )
    # The single model line uses ``model_grid``.  No observed epoch is passed
    # to this plotting call.
    lightcurve_axis.plot(
        model_grid - plot_center,
        native_model_magnitude,
        color=red,
        linewidth=2.4,
        zorder=4,
    )
    lightcurve_axis.set_xlim(
        float(model_grid[0] - plot_center), float(model_grid[-1] - plot_center)
    )
    finite_data = data_magnitude[np.isfinite(data_magnitude)]
    finite_model = native_model_magnitude[np.isfinite(native_model_magnitude)]
    if finite_data.size == 0 or finite_model.size == 0:
        raise ValueError("F146 display arrays contain no finite values")
    data_low, data_high = np.quantile(finite_data, [0.01, 0.99])
    low = min(float(data_low), float(np.min(finite_model)))
    high = max(float(data_high), float(np.max(finite_model)))
    # Keep isolated noisy points from setting a large empty vertical margin.
    padding = max(0.08 * (high - low), 0.15)
    lightcurve_axis.set_ylim(high + padding, low - padding)
    lightcurve_axis.set_xlabel(r"$t-t_0$ [day]", fontsize=17, labelpad=6)
    lightcurve_axis.set_ylabel("Roman F146 [mag]", fontsize=17, labelpad=6)
    lightcurve_axis.tick_params(
        axis="both",
        which="major",
        labelsize=13,
        direction="in",
        top=True,
        right=True,
        length=7,
        width=1.5,
    )
    lightcurve_axis.grid(False)

    geometry_axis = figure.add_axes(
        # This is the second compact panel requested below the light curve.
        # Its wide aspect follows the nearly horizontal source path for this
        # event while ``equal`` keeps the lens-plane geometry undistorted.
        [0.63, 0.51, 0.30, 0.12],
        facecolor="white",
        zorder=20,
    )
    caustic_handle = None
    for branch_x, branch_y in caustic_branches:
        line = geometry_axis.plot(
            branch_x,
            branch_y,
            color="#6c6c6c",
            linewidth=1.4,
            zorder=2,
        )[0]
        if caustic_handle is None:
            caustic_handle = line
    trajectory_handle = geometry_axis.plot(
        trajectory_x,
        trajectory_y,
        color=blue,
        linewidth=1.9,
        zorder=4,
    )[0]
    finite_geometry_x = np.concatenate(
        [trajectory_x, *[branch_x for branch_x, _ in caustic_branches]]
    )
    finite_geometry_y = np.concatenate(
        [trajectory_y, *[branch_y for _, branch_y in caustic_branches]]
    )
    finite_geometry = np.isfinite(finite_geometry_x) & np.isfinite(finite_geometry_y)
    if not np.any(finite_geometry):
        raise ValueError("caustic/trajectory geometry contains no finite points")
    x_values = finite_geometry_x[finite_geometry]
    y_values = finite_geometry_y[finite_geometry]
    x_low, x_high = float(np.min(x_values)), float(np.max(x_values))
    y_low, y_high = float(np.min(y_values)), float(np.max(y_values))
    x_padding = max(0.06 * (x_high - x_low), 0.005)
    y_padding = max(0.12 * (y_high - y_low), 0.003)
    geometry_axis.set_xlim(x_low - x_padding, x_high + x_padding)
    geometry_axis.set_ylim(y_low - y_padding, y_high + y_padding)
    geometry_axis.set_aspect("equal", adjustable="box")
    geometry_axis.tick_params(
        axis="both",
        which="major",
        labelsize=12,
        direction="in",
        top=True,
        right=True,
        length=7,
        width=1.5,
    )
    if caustic_handle is not None:
        geometry_axis.legend(
            [caustic_handle, trajectory_handle],
            ["caustic", "source trajectory"],
            loc="upper left",
            fontsize=11,
            frameon=False,
            handlelength=2.0,
            borderpad=0.15,
            labelspacing=0.25,
        )
    geometry_axis.grid(False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=240,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    if pdf_output_path is not None:
        pdf_output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            pdf_output_path,
            format="pdf",
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.08,
        )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, default=NATIVE_DIR_DEFAULT)
    parser.add_argument("--vbm-dir", type=Path, default=VBM_DIR_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--native-build", type=Path, default=ROOT / "build")
    parser.add_argument("--burn", type=int, default=128)
    parser.add_argument("--max-corner-samples", type=int, default=20000)
    parser.add_argument("--lightcurve-half-width", type=float, default=1.0)
    parser.add_argument(
        "--q-rho-scale",
        choices=("log", "linear", "all-log"),
        default="all-log",
        help="display scale for q/rho, or all positive log-sampled parameters",
    )
    parser.add_argument(
        "--model-points",
        type=int,
        default=2400,
        help="number of uniform midpoint samples used only for model lines",
    )
    args = parser.parse_args()
    if args.burn < 0 or args.max_corner_samples < 1:
        parser.error("burn must be non-negative and max-corner-samples must be positive")
    if args.lightcurve_half_width <= 0.0 or args.model_points < 2:
        parser.error(
            "lightcurve-half-width must be positive and model-points must be >= 2"
        )

    # corner imports ArviZ, which writes a daily warning stamp.  Keep all
    # plotting caches in writable temporary directories.
    cache_root = Path("/tmp/lcbinint-plot-cache")
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")

    # The archived native chain was generated by this selectable extension.
    # Inserting it before the first model evaluation keeps the figure tied to
    # the recorded native implementation.
    sys.path.insert(0, str(args.native_build.resolve()))

    native_dir = args.native_dir.resolve()
    vbm_dir = args.vbm_dir.resolve()
    output_dir = args.output_dir.resolve()
    data = np.loadtxt(EVENT_DIR / "9910005.dat", comments="#")
    raw = np.loadtxt(EVENT_DIR / "9910005.all.lc", comments="#")
    if data.shape[0] != raw.shape[0] or not np.allclose(data[:, 0], raw[:, 0]):
        raise ValueError("prepared and raw light-curve epochs do not match")
    data_times, data_flux, data_error = data.T
    truth_manifest = json.loads((EVENT_DIR / "truth.json").read_text(encoding="utf-8"))
    truth_parameters = _truth_parameters(truth_manifest)
    source_magnitude_f146 = _source_mag_f146(EVENT_DIR / "9910005.all.lc")

    native_iteration, native_phi, native_config, native_step, native_walker = _best_sample(
        native_dir, args.burn
    )
    vbm_iteration, vbm_phi, vbm_config, vbm_step, vbm_walker = _best_sample(
        vbm_dir, args.burn
    )
    native_parameters = _model_parameters(native_phi)
    vbm_parameters = _model_parameters(vbm_phi)

    # Profile the linear source and baseline flux using the actual data epochs.
    # This is a fit operation; the display curves themselves are evaluated on
    # the separate uniform grid constructed below.
    native_data_a = _native_magnification(
        data_times, native_parameters, native_config, native_dir
    )
    vbm_data_a = _vbm_magnification(data_times, vbm_parameters, vbm_config)
    truth_data_a = np.asarray(raw[:, 3], dtype=float)
    native_flux, native_chi2 = _linear_flux_fit(native_data_a, data_flux, data_error)
    vbm_flux, vbm_chi2 = _linear_flux_fit(vbm_data_a, data_flux, data_error)
    truth_flux, truth_chi2 = _linear_flux_fit(truth_data_a, data_flux, data_error)

    plot_center = float(truth_manifest["t0_day"])
    model_grid = _model_grid(
        plot_center, args.lightcurve_half_width, args.model_points
    )
    native_grid_a = _native_grid_magnification(
        model_grid, native_parameters, native_config
    )
    native_model_flux = native_flux[0] * (native_grid_a - 1.0) + native_flux[1]
    native_model_magnitude = _f146_magnitude(
        native_model_flux, native_flux[0], source_magnitude_f146
    )
    # Use the same VBM-coordinate LightCurve object for both caustics and the
    # source path so the plotted geometry follows the model's angle convention.
    geometry_curve = _native_curve(native_config)
    caustics = geometry_curve.caustics(native_parameters)
    trajectory = geometry_curve.source_trajectory(model_grid, native_parameters)
    trajectory_at_t0 = geometry_curve.source_trajectory(
        np.asarray([plot_center], dtype=float), native_parameters
    )
    caustic_branches = [
        (np.asarray(branch_x, dtype=float), np.asarray(branch_y, dtype=float))
        for branch_x, branch_y in zip(caustics.x, caustics.y)
    ]
    trajectory_x = np.asarray(trajectory.x, dtype=float)
    trajectory_y = np.asarray(trajectory.y, dtype=float)
    trajectory_t0 = (
        float(trajectory_at_t0.x[0]),
        float(trajectory_at_t0.y[0]),
    )

    native_chain_iteration, native_chain, _ = _load_chain(native_dir, args.burn)
    vbm_chain_iteration, vbm_chain, _ = _load_chain(vbm_dir, args.burn)
    if native_chain_iteration != native_iteration or vbm_chain_iteration != vbm_iteration:
        raise ValueError("chain snapshot changed while preparing the figure")
    native_samples = _corner_samples(
        native_chain, args.burn, args.max_corner_samples, 9910005
    )
    vbm_samples = _corner_samples(
        vbm_chain, args.burn, args.max_corner_samples, 9910006
    )
    if args.q_rho_scale == "all-log":
        corner_labels = ALL_LOG_LABELS
    elif args.q_rho_scale == "log":
        corner_labels = PLOT_LABELS
    else:
        corner_labels = LINEAR_Q_RHO_LABELS
    native_samples = _corner_scale_samples(native_samples, args.q_rho_scale)
    vbm_samples = _corner_scale_samples(vbm_samples, args.q_rho_scale)
    truth_corner = _corner_scale_samples(_truth_values(EVENT_DIR), args.q_rho_scale)

    plot_mask = (
        (data_times >= plot_center - args.lightcurve_half_width)
        & (data_times <= plot_center + args.lightcurve_half_width)
        & np.isfinite(data_flux)
        & (data_flux > 0.0)
    )
    if not np.any(plot_mask):
        raise ValueError("light-curve window has no positive finite F146 data")
    data_magnitude = _f146_magnitude(
        data_flux[plot_mask], native_flux[0], source_magnitude_f146
    )
    image_path = output_dir / "corner_lightcurve.png"
    pdf_path = output_dir / "corner_lightcurve.pdf"
    _plot_corner_with_lightcurve(
        native_samples,
        vbm_samples,
        truth_corner,
        corner_labels,
        model_grid,
        data_times[plot_mask],
        data_magnitude,
        native_model_magnitude,
        caustic_branches,
        trajectory_x,
        trajectory_y,
        plot_center,
        image_path,
        pdf_path,
    )
    spacing = float(model_grid[1] - model_grid[0])
    metadata = {
        "burn": args.burn,
        "native": {
            "chain_dir": str(native_dir),
            "iteration": native_iteration,
            "best_step": native_step,
            "best_walker": native_walker,
            "parameters": native_parameters,
            "Fs": float(native_flux[0]),
            "Fbase": float(native_flux[1]),
            "chi2": float(native_chi2),
        },
        "VBM": {
            "chain_dir": str(vbm_dir),
            "iteration": vbm_iteration,
            "best_step": vbm_step,
            "best_walker": vbm_walker,
            "parameters": vbm_parameters,
            "Fs": float(vbm_flux[0]),
            "Fbase": float(vbm_flux[1]),
            "chi2": float(vbm_chi2),
        },
        "truth": {
            "parameters": truth_parameters,
            "Fs": float(truth_flux[0]),
            "Fbase": float(truth_flux[1]),
            "chi2": float(truth_chi2),
        },
        "display": {
            "model": "lcbinint best-fit",
            "quantity": "Roman F146 magnitude",
            "source_magnitude_f146": source_magnitude_f146,
            "magnitude_definition": "source_mag_F146 - 2.5 log10(total_flux / Fs)",
            "q_rho_scale": args.q_rho_scale,
        },
        "geometry": {
            "model": "lcbinint best-fit",
            "coordinates": "vbm",
            "caustic_branches": len(caustic_branches),
            "trajectory_grid": "same dedicated uniform model grid as light curve",
            "trajectory_points": int(trajectory_x.size),
            "t0_source_position": [trajectory_t0[0], trajectory_t0[1]],
        },
        "model_grid": {
            "construction": "uniform midpoint grid independent of observed epochs",
            "n_points": args.model_points,
            "lower_day": float(model_grid[0]),
            "upper_day": float(model_grid[-1]),
            "spacing_day": spacing,
            "center_day": plot_center,
            "center_definition": "t0_day",
            "half_width_day": args.lightcurve_half_width,
        },
        "data_points": int(data_times.size),
        "plot_data_points": int(np.count_nonzero(plot_mask)),
        "png": str(image_path),
        "pdf": str(pdf_path),
    }
    metadata_path = output_dir / "corner_lightcurve.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"native: iteration={native_iteration}, chi2={native_chi2:.6f}")
    print(f"VBM: iteration={vbm_iteration}, chi2={vbm_chi2:.6f}")
    print(f"truth: chi2={truth_chi2:.6f}")
    print(
        f"model grid: {args.model_points} points, spacing={spacing:.8f} day; "
        f"plot data points={np.count_nonzero(plot_mask)}"
    )
    print(f"corner+lightcurve: {image_path}")


if __name__ == "__main__":
    main()
