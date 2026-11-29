#!/usr/bin/env python3
"""Plot the live best posterior light curves for the two Roman engines."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import site
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
EVENT_DIR = ROOT / "data/events/roman-9910005"
NATIVE_DIR_DEFAULT = EVENT_DIR / "emcee_warmup"
VBM_DIR_DEFAULT = EVENT_DIR / "emcee_vbm"
OUTPUT_DIR_DEFAULT = EVENT_DIR / "emcee_engine_compare"

for _site_path in [*site.getsitepackages(), site.getusersitepackages()]:
    if _site_path and _site_path not in sys.path:
        sys.path.append(_site_path)
sys.path.insert(0, str(BUILD))


def _read_backend(path: Path, retries: int = 30) -> tuple[int, np.ndarray, np.ndarray]:
    """Read a consistent prefix while the sampler may still append samples."""

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with h5py.File(path, "r", swmr=True) as handle:
                group = handle["mcmc"]
                iteration = int(group.attrs["iteration"])
                if iteration < 1:
                    raise ValueError("backend has no stored samples")
                chain = np.asarray(group["chain"][:iteration], dtype=float)
                log_prob = np.asarray(group["log_prob"][:iteration], dtype=float)
                if chain.shape[0] != iteration or log_prob.shape[0] != iteration:
                    raise ValueError("backend datasets have inconsistent lengths")
            return iteration, chain, log_prob
        except (OSError, KeyError, ValueError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(0.2)
    raise RuntimeError(f"could not read a consistent snapshot from {path}: {last_error}")


def _best_sample(
    chain_dir: Path, burn: int
) -> tuple[int, np.ndarray, dict[str, object], int, int]:
    config = json.loads((chain_dir / "run_config.json").read_text(encoding="utf-8"))
    iteration, chain_z, log_prob = _read_backend(chain_dir / "chain.h5")
    if not 0 <= burn < iteration:
        raise ValueError(f"burn={burn} is invalid for iteration={iteration}")
    finite = np.isfinite(log_prob[burn:])
    if not np.any(finite):
        raise ValueError(f"no finite posterior samples after burn={burn}")
    retained_log_prob = np.where(finite, log_prob[burn:], -np.inf)
    flat_index = int(np.argmax(retained_log_prob))
    step, walker = np.unravel_index(flat_index, retained_log_prob.shape)
    center = np.asarray(config["center"], dtype=float)
    scales = np.asarray(config["scales"], dtype=float)
    phi = center + scales * chain_z[burn + step, walker]
    return iteration, phi, config, int(step + burn), int(walker)


def _model_parameters(phi: np.ndarray) -> dict[str, float]:
    return {
        "t0": float(phi[0]),
        "tE": float(np.exp(phi[1])),
        "u0": float(phi[2]),
        "q": float(np.exp(phi[3])),
        "s": float(np.exp(phi[4])),
        "alpha": float(phi[5]),
        "rho": float(np.exp(phi[6])),
    }


def _truth_parameters(truth: dict[str, object]) -> dict[str, float]:
    alpha_deg = (180.0 - float(truth["alpha_deg"])) % 360.0
    if alpha_deg >= 180.0:
        alpha_deg -= 360.0
    return {
        "t0": float(truth["t0_day"]),
        "tE": float(truth["tE_days"]),
        "u0": -float(truth["u0"]),
        "q": float(truth["planet_q"]),
        "s": float(truth["planet_s"]),
        "alpha": float(np.deg2rad(alpha_deg)),
        "rho": float(truth["rho"]),
    }


def _native_magnification(
    times: np.ndarray,
    parameters: dict[str, float],
    config: dict[str, object],
    chain_dir: Path,
) -> np.ndarray:
    import lcbinint

    curve = lcbinint.LightCurve(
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
    warmup_path = chain_dir / "warmup_report.pkl"
    if (
        bool(config.get("warmup_enabled"))
        and warmup_path.is_file()
        and hasattr(curve, "use_warmup_report")
    ):
        with warmup_path.open("rb") as handle:
            report = pickle.load(handle)
        curve.use_warmup_report(report, times)
        # Reuse the exact plan recorded with this chain.  The public call can
        # deliberately fall back to automatic routing for proposals outside
        # the warm-up neighbourhood; the plot should reproduce the geometry
        # and flux that were stored by the sampler itself.
        try:
            from lcbinint.warmup import METHOD_NAMES

            preplanned = getattr(curve._native, "_magnification_preplanned")
            methods = [METHOD_NAMES.index(method) for method in report.methods]
            return np.asarray(
                preplanned(times, parameters, methods, report.resolutions.tolist()),
                dtype=float,
            )
        except (AttributeError, ImportError, KeyError, ValueError):
            pass
    return np.asarray(curve.magnification(times, parameters), dtype=float)


def _vbm_magnification(
    times: np.ndarray,
    parameters: dict[str, float],
    config: dict[str, object],
) -> np.ndarray:
    import VBMicrolensing

    vbm = VBMicrolensing.VBMicrolensing()
    vbm.Tol = float(config.get("tol", 1.0e-3))
    vbm.RelTol = float(config.get("reltol", 1.0e-3))
    vbm.a1 = 0.0
    vbm.a2 = 0.0
    vbm_parameters = [
        float(np.log(parameters["s"])),
        float(np.log(parameters["q"])),
        float(parameters["u0"]),
        float(parameters["alpha"]),
        float(np.log(parameters["rho"])),
        float(np.log(parameters["tE"])),
        float(parameters["t0"]),
    ]
    values = vbm.BinaryLightCurve(vbm_parameters, times.tolist())[0]
    return np.asarray(values, dtype=float)


def _linear_flux_fit(
    magnification: np.ndarray,
    flux: np.ndarray,
    flux_error: np.ndarray,
) -> tuple[np.ndarray, float]:
    design = np.column_stack((magnification - 1.0, np.ones_like(magnification)))
    weights = 1.0 / np.square(flux_error)
    normal = design.T @ (weights[:, None] * design)
    rhs = design.T @ (weights * flux)
    fitted = np.linalg.solve(normal, rhs)
    residual = (flux - design @ fitted) / flux_error
    return fitted, float(residual @ residual)


def _plot_segments(ax, times: np.ndarray, values: np.ndarray, **kwargs: object) -> None:
    if times.size < 2:
        return
    # Do not draw a model line across a long observing gap.
    breaks = np.flatnonzero(np.diff(times) > 0.05) + 1
    for segment in np.split(np.arange(times.size), breaks):
        if segment.size >= 2:
            ax.plot(times[segment], values[segment], **kwargs)


def _set_y_limits(ax, values: list[np.ndarray]) -> None:
    finite = np.concatenate([item[np.isfinite(item)] for item in values])
    low, high = np.quantile(finite, [0.002, 0.998])
    span = max(float(high - low), 1.0)
    pad = 0.05 * span
    ax.set_ylim(float(low - pad), float(high + pad))


def _set_residual_limits(ax, values: list[np.ndarray]) -> None:
    finite = np.concatenate([item[np.isfinite(item)] for item in values])
    low, high = np.quantile(finite, [0.005, 0.995])
    limit = max(abs(float(low)), abs(float(high)), 1.0)
    ax.set_ylim(-1.1 * limit, 1.1 * limit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, default=NATIVE_DIR_DEFAULT)
    parser.add_argument("--vbm-dir", type=Path, default=VBM_DIR_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument(
        "--native-build",
        type=Path,
        default=BUILD,
        help="directory containing the native lcbinint Python package",
    )
    parser.add_argument("--burn", type=int, default=128)
    args = parser.parse_args()
    if args.burn < 0:
        parser.error("burn must be non-negative")
    # The HDF chain was generated by the native build recorded in its
    # run_config.  Keeping this selectable also lets a plot be reproduced
    # from an archived chain-compatible build without touching the checkout.
    sys.path.insert(0, str(args.native_build.resolve()))

    cache_root = Path("/tmp/lcbinint-plot-cache")
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = np.loadtxt(EVENT_DIR / "9910005.dat", comments="#")
    raw = np.loadtxt(EVENT_DIR / "9910005.all.lc", comments="#")
    times, flux, flux_error = data.T
    truth = json.loads((EVENT_DIR / "truth.json").read_text(encoding="utf-8"))
    truth_parameters = _truth_parameters(truth)

    native_iteration, native_phi, native_config, native_step, native_walker = (
        _best_sample(args.native_dir.resolve(), args.burn)
    )
    vbm_iteration, vbm_phi, vbm_config, vbm_step, vbm_walker = _best_sample(
        args.vbm_dir.resolve(), args.burn
    )
    native_parameters = _model_parameters(native_phi)
    vbm_parameters = _model_parameters(vbm_phi)

    native_a = _native_magnification(
        times, native_parameters, native_config, args.native_dir.resolve()
    )
    vbm_a = _vbm_magnification(times, vbm_parameters, vbm_config)
    truth_a = np.asarray(raw[:, 3], dtype=float)
    native_flux_params, native_chi2 = _linear_flux_fit(native_a, flux, flux_error)
    vbm_flux_params, vbm_chi2 = _linear_flux_fit(vbm_a, flux, flux_error)
    truth_flux_params, truth_chi2 = _linear_flux_fit(truth_a, flux, flux_error)
    native_model_flux = native_flux_params[0] * (native_a - 1.0) + native_flux_params[1]
    vbm_model_flux = vbm_flux_params[0] * (vbm_a - 1.0) + vbm_flux_params[1]
    truth_model_flux = truth_flux_params[0] * (truth_a - 1.0) + truth_flux_params[1]
    native_residual = flux - native_model_flux
    vbm_residual = flux - vbm_model_flux
    truth_residual = flux - truth_model_flux
    if not np.all(
        np.isfinite(native_model_flux)
        & np.isfinite(vbm_model_flux)
        & np.isfinite(truth_model_flux)
    ):
        raise ValueError("best or truth light curve contains non-finite values")

    event_center = float(truth["t0_day"])
    event_half_width = 30.0
    peak_center = float(truth["truth_peak_time_day"])
    peak_half_width = 1.0
    windows = [
        (event_center - event_half_width, event_center + event_half_width),
        (peak_center - peak_half_width, peak_center + peak_half_width),
    ]

    red = "#d62728"
    blue = "#1f77b4"
    black = "#222222"
    gray = "#555555"
    figure, axes = plt.subplots(
        4,
        1,
        figsize=(12, 11),
        gridspec_kw={"height_ratios": [1.0, 0.42, 1.15, 0.52]},
        constrained_layout=True,
    )
    for index, (flux_axis, residual_axis, (lo, hi)) in enumerate(
        zip(axes[::2], axes[1::2], windows)
    ):
        mask = (times >= lo) & (times <= hi)
        if not np.any(mask):
            raise ValueError(f"plot window [{lo}, {hi}] has no data")
        flux_axis.scatter(
            times[mask],
            flux[mask],
            s=18 if index == 0 else 34,
            color=gray,
            alpha=0.48,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )
        _plot_segments(
            flux_axis,
            times[mask],
            native_model_flux[mask],
            color=red,
            linewidth=1.8,
            zorder=4,
        )
        _plot_segments(
            flux_axis,
            times[mask],
            vbm_model_flux[mask],
            color=blue,
            linewidth=1.8,
            zorder=5,
        )
        _plot_segments(
            flux_axis,
            times[mask],
            truth_model_flux[mask],
            color=black,
            linewidth=1.0,
            linestyle="--",
            alpha=0.75,
            zorder=2,
        )
        flux_axis.set_xlim(lo, hi)
        _set_y_limits(
            flux_axis,
            [flux[mask], native_model_flux[mask], vbm_model_flux[mask], truth_model_flux[mask]],
        )
        flux_axis.set_ylabel("flux")
        flux_axis.grid(axis="y", color="#d9d9d9", linewidth=0.7, alpha=0.7)
        flux_axis.set_axisbelow(True)
        flux_axis.tick_params(direction="in", top=True, right=True)
        flux_axis.set_title("event window" if index == 0 else "anomaly", loc="left", pad=5)

        residual_axis.scatter(
            times[mask],
            native_residual[mask],
            s=9 if index == 0 else 15,
            color=red,
            alpha=0.45,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )
        residual_axis.scatter(
            times[mask],
            vbm_residual[mask],
            s=9 if index == 0 else 15,
            color=blue,
            alpha=0.45,
            linewidths=0,
            rasterized=True,
            zorder=4,
        )
        residual_axis.scatter(
            times[mask],
            truth_residual[mask],
            s=6 if index == 0 else 11,
            color=black,
            alpha=0.28,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        residual_axis.axhline(0.0, color=black, linewidth=0.8, zorder=1)
        residual_axis.set_xlim(lo, hi)
        _set_residual_limits(
            residual_axis,
            [native_residual[mask], vbm_residual[mask], truth_residual[mask]],
        )
        residual_axis.set_ylabel("data − model")
        residual_axis.grid(axis="y", color="#d9d9d9", linewidth=0.7, alpha=0.7)
        residual_axis.set_axisbelow(True)
        residual_axis.tick_params(direction="in", top=True, right=True)
    axes[-1].set_xlabel("simulation day")
    axes[0].legend(
        handles=[
            Line2D([0], [0], color=red, linewidth=1.8, label="lcbinint best"),
            Line2D([0], [0], color=blue, linewidth=1.8, label="VBM best"),
            Line2D([0], [0], color=black, linewidth=1.0, linestyle="--", label="truth"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=gray, markersize=6, label="data"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=9,
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "best_lightcurve.png"
    figure.savefig(image_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    metadata = {
        "burn": args.burn,
        "native": {
            "chain_dir": str(args.native_dir.resolve()),
            "iteration": native_iteration,
            "best_step": native_step,
            "best_walker": native_walker,
            "parameters": native_parameters,
            "Fs": float(native_flux_params[0]),
            "Fbase": float(native_flux_params[1]),
            "chi2": native_chi2,
        },
        "VBM": {
            "chain_dir": str(args.vbm_dir.resolve()),
            "iteration": vbm_iteration,
            "best_step": vbm_step,
            "best_walker": vbm_walker,
            "parameters": vbm_parameters,
            "Fs": float(vbm_flux_params[0]),
            "Fbase": float(vbm_flux_params[1]),
            "chi2": vbm_chi2,
        },
        "truth": {
            "parameters": truth_parameters,
            "Fs": float(truth_flux_params[0]),
            "Fbase": float(truth_flux_params[1]),
            "chi2": truth_chi2,
        },
        "windows": {
            "event": [event_center - event_half_width, event_center + event_half_width],
            "anomaly": [peak_center - peak_half_width, peak_center + peak_half_width],
        },
        "png": str(image_path),
    }
    metadata_path = output_dir / "best_lightcurve.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"native: iteration={native_iteration}, chi2={native_chi2:.6f}")
    print(f"VBM: iteration={vbm_iteration}, chi2={vbm_chi2:.6f}")
    print(f"truth: chi2={truth_chi2:.6f}")
    print(f"lightcurve: {image_path}")


if __name__ == "__main__":
    main()
