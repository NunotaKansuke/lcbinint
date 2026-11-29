#!/usr/bin/env python3
"""Run a truth-known emcee recovery test with standalone VBMicrolensing.

The complete GULLS time series is fitted with the Python VBMicrolensing
``BinaryLightCurve`` API. GULLS writes its simulated curve through the same
VBM finite-source convention after the x-mirror conversion used by the native
runner: ``u0_lcbinint = -u0_GULLS`` and
``alpha_lcbinint = 180 deg - alpha_GULLS`` (wrapped to ``[-180, 180)``).

Run from the repository root with:

    python tests/diagnostics/roman_9910005_vbm_emcee.py --event-id 9910005

The HDF backend is resumable. Increase --steps and pass --resume to continue an
existing run without replacing its chain.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import site
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

# Each worker runs native numerical code. Keep BLAS/OpenMP from multiplying
# the explicitly bounded process count.
for _variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
DEFAULT_EVENT_ID = 9910003
EVENT_ID = DEFAULT_EVENT_ID
EVENT_DIR = ROOT / f"data/events/roman-{EVENT_ID}"
DATA_PATH = EVENT_DIR / f"{EVENT_ID}.dat"
RAW_PATH = EVENT_DIR / f"{EVENT_ID}.all.lc"
TRUTH_PATH = EVENT_DIR / "truth.json"
SOURCE_PATH = EVENT_DIR / "source.json"
OUTPUT_DEFAULT = EVENT_DIR / "emcee_vbm"


def _configure_event(event_id: int) -> None:
    global EVENT_ID, EVENT_DIR, DATA_PATH, RAW_PATH, TRUTH_PATH, SOURCE_PATH
    global OUTPUT_DEFAULT
    EVENT_ID = int(event_id)
    EVENT_DIR = ROOT / f"data/events/roman-{EVENT_ID}"
    DATA_PATH = EVENT_DIR / f"{EVENT_ID}.dat"
    RAW_PATH = EVENT_DIR / f"{EVENT_ID}.all.lc"
    TRUTH_PATH = EVENT_DIR / "truth.json"
    SOURCE_PATH = EVENT_DIR / "source.json"
    OUTPUT_DEFAULT = EVENT_DIR / "emcee_vbm"


for _site_path in [*site.getsitepackages(), site.getusersitepackages()]:
    if _site_path and _site_path not in sys.path:
        sys.path.append(_site_path)
sys.path.insert(0, str(BUILD))

import emcee
import numpy as np

import lcbinint
import VBMicrolensing

PARAMETER_NAMES = (
    "t0_day",
    "log_tE",
    "u0_lcbinint",
    "log_q",
    "log_s",
    "alpha_lcbinint_rad",
    "log_rho",
)


class RetryingHDFBackend(emcee.backends.HDFBackend):
    """Retry transient HDF5 lock conflicts between sampler and read-only watchers."""

    def save_step(self, state, accepted) -> None:
        max_attempts = 12
        for attempt in range(max_attempts):
            try:
                super().save_step(state, accepted)
                return
            except OSError as error:
                is_lock_conflict = (
                    error.errno in (errno.EAGAIN, errno.EWOULDBLOCK)
                    and "lock" in str(error).lower()
                )
                if not is_lock_conflict or attempt + 1 == max_attempts:
                    raise
                delay = min(0.05 * (2**attempt), 1.0)
                print(
                    f"HDF5 writer lock busy; retry {attempt + 1}/{max_attempts - 1} "
                    f"after {delay:.2f}s",
                    flush=True,
                )
                time.sleep(delay)


PLOTTED_NAMES = (
    "t0_day",
    "tE_days",
    "u0_lcbinint",
    "log10_q",
    "s",
    "alpha_lcbinint_deg",
    "log10_rho",
)
PLOT_LABELS = (
    r"$t_0$ [simulation day]",
    r"$t_E$ [day]",
    r"$u_{0,\rm lcbinint}$",
    r"$\log_{10}q$",
    r"$s$",
    r"$\alpha_{\rm lcbinint}$ [deg]",
    r"$\log_{10}\rho$",
)

MODEL_TOL = 1.0e-3
MODEL_RELTOL = 1.0e-3
RHO_PRIOR_LOWER = 1.0e-5
INITIAL_SPREAD = 0.1

_WORKER: dict[str, object] = {}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_value(*arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), *arguments],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def _read_raw_header(path: Path) -> dict[str, list[float]]:
    output: dict[str, list[float]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("#") or ":" not in line:
                continue
            key, value = line[1:].split(":", 1)
            try:
                output[key.strip()] = [float(item) for item in value.split()]
            except ValueError:
                continue
    return output


def _gulls_to_lcbinint_truth(truth: dict[str, object]) -> dict[str, float]:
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


def _center_and_scales(
    truth: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parameters = _gulls_to_lcbinint_truth(truth)
    center = np.asarray(
        [
            parameters["t0"],
            np.log(parameters["tE"]),
            parameters["u0"],
            np.log(parameters["q"]),
            np.log(parameters["s"]),
            parameters["alpha"],
            np.log(parameters["rho"]),
        ],
        dtype=float,
    )
    # Proposal scales are physical-coordinate scales; initial walker scatter
    # is args.initial_spread times these values.
    scales = np.asarray(
        [
            0.02,
            0.06,
            0.003,
            0.10,
            0.02,
            0.035,
            0.15,
        ],
        dtype=float,
    )
    bounds = np.asarray(
        [
            [0.0, 100.0],
            [np.log(8.0), np.log(120.0)],
            [-0.25, 0.25],
            [np.log(1.0e-5), np.log(1.0e-2)],
            [np.log(0.55), np.log(1.8)],
            [-np.pi, np.pi],
            [np.log(RHO_PRIOR_LOWER), np.log(0.05)],
        ],
        dtype=float,
    )
    return center, scales, bounds


class _VBMCurve:
    """Small LightCurve-compatible adapter around standalone VBMicrolensing."""

    def __init__(self, tol: float, reltol: float):
        self._vbm = VBMicrolensing.VBMicrolensing()
        self._vbm.Tol = float(tol)
        self._vbm.RelTol = float(reltol)
        # The Roman 9910005 injection is uniform-source (LimbDarkeningU=0).
        self._vbm.a1 = 0.0
        self._vbm.a2 = 0.0

    @staticmethod
    def _parameters(parameters: dict[str, float]) -> list[float]:
        # VBMicrolensing BinaryLightCurve order:
        # [log(s), log(q), u0, alpha, log(rho), log(tE), t0].
        return [
            float(np.log(parameters["s"])),
            float(np.log(parameters["q"])),
            float(parameters["u0"]),
            float(parameters["alpha"]),
            float(np.log(parameters["rho"])),
            float(np.log(parameters["tE"])),
            float(parameters["t0"]),
        ]

    def magnification(
        self, times: np.ndarray, parameters: dict[str, float]
    ) -> np.ndarray:
        values = self._vbm.BinaryLightCurve(
            self._parameters(parameters), np.asarray(times, dtype=float).tolist()
        )[0]
        return np.asarray(values, dtype=float)

    def info(self, times: np.ndarray, parameters: dict[str, float]):
        values = self.magnification(times, parameters)
        return SimpleNamespace(
            finite_source_converged=np.ones(values.shape, dtype=bool),
            finite_source_magnifications=values,
            statuses=["VBMicrolensing"] * values.size,
        )


def _new_curve(
    tol: float,
    reltol: float,
    source_bins: int | None = None,
    inverse_ray_grid: str = "auto",
):
    del source_bins, inverse_ray_grid
    return _VBMCurve(tol, reltol)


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


def _linear_flux_stats(
    magnification: np.ndarray,
    flux: np.ndarray,
    flux_error: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    design = np.column_stack((magnification - 1.0, np.ones_like(magnification)))
    weights = 1.0 / np.square(flux_error)
    normal = design.T @ (weights[:, None] * design)
    sign, logdet = np.linalg.slogdet(normal)
    if sign <= 0.0 or not np.isfinite(logdet):
        raise FloatingPointError("linear flux normal matrix is not positive definite")
    rhs = design.T @ (weights * flux)
    source_flux, baseline_flux = np.linalg.solve(normal, rhs)
    residual = (flux - design @ np.asarray([source_flux, baseline_flux])) / flux_error
    chi2 = float(residual @ residual)
    if not np.isfinite(chi2) or chi2 <= 0.0:
        raise FloatingPointError("invalid residual chi-square")
    return np.asarray([source_flux, baseline_flux]), chi2, float(logdet)


def _load_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    for path in (DATA_PATH, RAW_PATH, TRUTH_PATH, SOURCE_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"required Roman {EVENT_ID} artifact is missing: {path}"
            )

    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    source = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    if int(truth["event_id"]) != EVENT_ID or int(source["event_id"]) != EVENT_ID:
        raise ValueError(f"event ID in truth/source metadata does not match {EVENT_ID}")
    hashes = source["gulls_run_artifacts"]
    if _sha256(DATA_PATH) != hashes["prepared_lightcurve"]["sha256"]:
        raise ValueError("prepared lightcurve SHA-256 does not match source.json")
    if _sha256(RAW_PATH) != hashes["raw_gulls_lightcurve"]["sha256"]:
        raise ValueError("raw GULLS lightcurve SHA-256 does not match source.json")

    data = np.loadtxt(DATA_PATH, comments="#")
    raw = np.loadtxt(RAW_PATH, comments="#")
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"expected time, flux, error columns; got {data.shape}")
    if raw.ndim != 2 or raw.shape[1] < 4:
        raise ValueError(
            f"expected GULLS raw product with at least four columns; got {raw.shape}"
        )
    if data.shape[0] != int(truth["n_points"]) or raw.shape[0] != data.shape[0]:
        raise ValueError("GULLS/Hammlet point count does not match the truth manifest")
    if not np.all(np.isfinite(data)) or np.any(data[:, 2] <= 0.0):
        raise ValueError("prepared photometry contains invalid values")
    if not np.all(np.diff(data[:, 0]) > 0.0):
        raise ValueError("Roman observation times must be strictly increasing")
    if not np.allclose(data, raw[:, :3], rtol=3.0e-12, atol=1.0e-11):
        raise ValueError(
            "Hammlet-ready data do not match the first three raw GULLS columns"
        )

    header = _read_raw_header(RAW_PATH)
    event_header = header.get("Event")
    planet_header = header.get("Planet")
    if (
        event_header is None
        or len(event_header) < 5
        or planet_header is None
        or len(planet_header) < 6
    ):
        raise ValueError("raw GULLS file lacks the expected Event/Planet truth headers")
    expected_event = [
        float(truth["u0"]),
        float(truth["alpha_deg"]),
        float(truth["t0_day"]),
        float(truth["tE_days"]),
        float(truth["rho"]),
    ]
    if not np.allclose(event_header[:5], expected_event, rtol=5.0e-5, atol=2.0e-7):
        raise ValueError("raw GULLS #Event parameters disagree with the truth manifest")
    if not np.allclose(
        [planet_header[4], planet_header[5]],
        [float(truth["planet_q"]), float(truth["planet_s"])],
        rtol=5.0e-5,
        atol=2.0e-8,
    ):
        raise ValueError("raw GULLS #Planet q/s disagree with the truth manifest")
    if header.get("LimbDarkeningU", [float("nan")])[0] != 0.0:
        raise ValueError(
            "this recovery runner expects the uniform-source GULLS simulation"
        )

    return (
        data[:, 0].astype(float),
        data[:, 1].astype(float),
        data[:, 2].astype(float),
        raw[:, 3].astype(float),
        truth,
        source,
    )


def _initialize_worker(
    times: np.ndarray,
    flux: np.ndarray,
    flux_error: np.ndarray,
    center: np.ndarray,
    scales: np.ndarray,
    bounds: np.ndarray,
    tol: float,
    reltol: float,
    source_bins: int | None,
    inverse_ray_grid: str,
    warmup_report,
) -> None:
    global _WORKER
    native_path = Path(lcbinint._native.__file__).resolve()
    if BUILD.resolve() not in native_path.parents:
        raise RuntimeError(f"loaded non-local lcbinint extension: {native_path}")
    curve = _new_curve(tol, reltol, source_bins, inverse_ray_grid)
    if warmup_report is not None:
        curve.use_warmup_report(warmup_report, times)
    _WORKER = {
        "times": times,
        "flux": flux,
        "flux_error": flux_error,
        "center": center,
        "scales": scales,
        "bounds": bounds,
        "curve": curve,
        "log_norm": -0.5 * float(np.sum(np.log(2.0 * np.pi * np.square(flux_error)))),
    }


def _warmup_summary(report) -> dict[str, object] | None:
    if report is None:
        return None
    status_counts = {
        status: int(report.statuses.count(status))
        for status in sorted(set(report.statuses))
    }
    method_counts = {
        method: int(report.methods.count(method))
        for method in sorted(set(report.methods))
    }
    max_resolution_by_method = {
        method: int(np.max(report.resolutions[np.asarray(report.methods) == method]))
        for method in method_counts
    }
    return {
        "all_calibrated": bool(report.all_calibrated),
        "epochs": len(report.times),
        "elapsed_seconds": float(report.elapsed_seconds),
        "status_counts": status_counts,
        "method_counts": method_counts,
        "maximum_resolution_by_method": max_resolution_by_method,
        "geometry_drift_monitor": (
            "root-free source/lens/rho checks; uses the plan inside its calibrated "
            "neighbourhood and falls back to automatic routing outside it"
        ),
    }


def _log_probability(z: np.ndarray) -> tuple[float, float]:
    z = np.asarray(z, dtype=float)
    center = _WORKER["center"]
    scales = _WORKER["scales"]
    phi = center + scales * z
    bounds = _WORKER["bounds"]
    if np.any(phi <= bounds[:, 0]) or np.any(phi >= bounds[:, 1]):
        return -np.inf, np.nan
    try:
        magnification = np.asarray(
            _WORKER["curve"].magnification(_WORKER["times"], _model_parameters(phi)),
            dtype=float,
        )
        if magnification.shape != _WORKER["times"].shape:
            return -np.inf, np.nan
        if not np.all(np.isfinite(magnification)):
            return -np.inf, np.nan
        _, chi2, logdet = _linear_flux_stats(
            magnification, _WORKER["flux"], _WORKER["flux_error"]
        )
    except (
        ArithmeticError,
        FloatingPointError,
        np.linalg.LinAlgError,
        RuntimeError,
        ValueError,
    ):
        return -np.inf, np.nan

    log_probability = float(_WORKER["log_norm"] - 0.5 * chi2 - 0.5 * logdet)
    return log_probability, chi2


def _quantiles(values: np.ndarray) -> dict[str, float]:
    q16, q50, q84 = np.quantile(np.asarray(values, dtype=float), [0.16, 0.50, 0.84])
    return {
        "q16": float(q16),
        "median": float(q50),
        "q84": float(q84),
        "minus": float(q50 - q16),
        "plus": float(q84 - q50),
    }


def _plotted_chain(chain_phi: np.ndarray) -> np.ndarray:
    plotted = np.empty_like(chain_phi)
    plotted[..., 0] = chain_phi[..., 0]
    plotted[..., 1] = np.exp(chain_phi[..., 1])
    plotted[..., 2] = chain_phi[..., 2]
    plotted[..., 3] = chain_phi[..., 3] / np.log(10.0)
    plotted[..., 4] = np.exp(chain_phi[..., 4])
    plotted[..., 5] = np.rad2deg(chain_phi[..., 5])
    plotted[..., 6] = chain_phi[..., 6] / np.log(10.0)
    return plotted


def _truth_plotted(truth: dict[str, object]) -> np.ndarray:
    native = _gulls_to_lcbinint_truth(truth)
    return np.asarray(
        [
            native["t0"],
            native["tE"],
            native["u0"],
            np.log10(native["q"]),
            native["s"],
            np.rad2deg(native["alpha"]),
            np.log10(native["rho"]),
        ],
        dtype=float,
    )


def _build_summary(
    *,
    args: argparse.Namespace,
    times: np.ndarray,
    flux: np.ndarray,
    flux_error: np.ndarray,
    truth: dict[str, object],
    source: dict[str, object],
    center: np.ndarray,
    scales: np.ndarray,
    chain_z: np.ndarray,
    log_prob: np.ndarray,
    chi2_chain: np.ndarray,
    acceptance: np.ndarray,
    curve,
    output_dir: Path,
) -> dict[str, object]:
    nu = len(times) - 2
    chain_phi = center[None, None, :] + scales[None, None, :] * chain_z
    burn = args.burn
    post_phi = chain_phi[burn:].reshape(-1, chain_phi.shape[-1])
    post_logp = log_prob[burn:].reshape(-1)
    post_chi2 = chi2_chain[burn:].reshape(-1)
    plotted_post = _plotted_chain(post_phi)
    truth_plotted = _truth_plotted(truth)
    best_index = int(np.argmax(post_logp))
    best = post_phi[best_index]
    best_parameters = _model_parameters(best)
    best_magnification = np.asarray(
        curve.magnification(times, best_parameters), dtype=float
    )
    best_flux, best_chi2, _ = _linear_flux_stats(best_magnification, flux, flux_error)
    if not np.isclose(best_chi2, post_chi2[best_index], rtol=2.0e-7, atol=1.0e-6):
        raise AssertionError(
            "stored chi-square blob disagrees with native reevaluation"
        )

    quantiles = {
        name: _quantiles(plotted_post[:, index])
        for index, name in enumerate(PLOTTED_NAMES)
    }
    intervals_cover_truth = {
        name: bool(
            quantiles[name]["q16"] <= truth_plotted[index] <= quantiles[name]["q84"]
        )
        for index, name in enumerate(PLOTTED_NAMES)
    }
    truth_validation = json.loads(
        (output_dir / "truth_curve_validation.json").read_text(encoding="utf-8")
    )
    truth_chi2 = float(truth_validation["truth_fit_chi2"])
    try:
        tau = np.asarray(
            emcee.autocorr.integrated_time(chain_phi, tol=0, quiet=True),
            dtype=float,
        )
        if not np.all(np.isfinite(tau)) or np.any(tau <= 0.0):
            raise RuntimeError("autocorrelation estimate is non-finite")
        tau_summary = {name: float(value) for name, value in zip(PARAMETER_NAMES, tau)}
        retained = args.steps - burn
        max_tau = float(np.max(tau))
        ratio = float(retained / max_tau)
        tau_error = None
    except (
        emcee.autocorr.AutocorrError,
        ValueError,
        RuntimeError,
        FloatingPointError,
    ) as error:
        tau_summary = None
        ratio = None
        tau_error = f"{type(error).__name__}: {error}"

    gulls_alpha = float(truth["alpha_deg"])
    lc_alpha = float(np.rad2deg(best[5]))
    best_alpha_gulls_equivalent = float((180.0 - lc_alpha) % 360.0)
    summary = {
        "repository": {
            "root": str(ROOT),
            "branch": _git_value("branch", "--show-current"),
            "commit": _git_value("rev-parse", "HEAD"),
            "engine": "VBMicrolensing",
            "vbm_module": str(Path(VBMicrolensing.__file__).resolve()),
            "native_extension": str(Path(lcbinint._native.__file__).resolve()),
            "native_extension_sha256": _sha256(
                Path(lcbinint._native.__file__).resolve()
            ),
        },
        "input": {
            "path": str(DATA_PATH),
            "sha256": _sha256(DATA_PATH),
            "raw_gulls_path": str(RAW_PATH),
            "raw_gulls_sha256": _sha256(RAW_PATH),
            "points": len(times),
            "time_unit": "GULLS simulation days relative to simulation_zero_jd",
            "time_min": float(times.min()),
            "time_max": float(times.max()),
            "filter": "Roman WFI F146",
            "truth": {
                key: truth[key]
                for key in (
                    "event_id",
                    "t0_day",
                    "tE_days",
                    "u0",
                    "alpha_deg",
                    "planet_q",
                    "planet_s",
                    "rho",
                    "n_points",
                )
            },
            "source_checkouts": source["repositories"],
        },
        "model": {
            "engine": "VBMicrolensing.BinaryLightCurve",
            "lens": "binary",
            "parallax": False,
            "lens_orbital_motion": False,
            "coordinates": "vbm",
            "source_profile": "uniform; GULLS LimbDarkeningU=0",
            "tol": args.tol,
            "reltol": args.reltol,
            "source_bins": args.source_bins,
            "inverse_ray_grid": args.inverse_ray_grid,
            "warmup": None,
            "alpha_u0_conversion": (
                "u0_lcbinint=-u0_GULLS; alpha_lcbinint=(180 deg-alpha_GULLS) "
                "wrapped to [-180,180); derived from x-mirrored VBM BinaryMag2Dark frame"
            ),
            "truth_alpha_gulls_deg": gulls_alpha,
            "truth_u0_gulls": float(truth["u0"]),
            "truth_alpha_lcbinint_deg": float(truth_plotted[5]),
            "truth_u0_lcbinint": float(truth_plotted[2]),
            "best_alpha_gulls_equivalent_deg": best_alpha_gulls_equivalent,
            "best_u0_lcbinint": float(best[2]),
            "flux_model": "(A - 1) * Fs + Fbase",
            "flux_parameters": "profiled/marginalized analytically with flat priors",
            "geometry_prior": (
                "uniform in t0, log(tE), u0, log(q), log(s), alpha, and log(rho), "
                "within the bounds recorded in run_config.json"
            ),
            "flux_error_scale": 1.0,
            "flux_error_scale_policy": "fixed; supplied per-point errors used as-is",
        },
        "sampler": {
            "name": "emcee",
            "version": emcee.__version__,
            "move": "70% DEMove + 30% StretchMove(a=2)",
            "walkers": args.walkers,
            "steps": int(chain_z.shape[0]),
            "burn_in_discarded": burn,
            "retained_steps": int(chain_z.shape[0]) - burn,
            "seed": args.seed,
            "processes": args.processes,
            "initial_spread_in_scaled_coordinates": args.initial_spread,
            "initial_walker_sigma_in_model_coordinates": {
                name: float(value)
                for name, value in zip(PARAMETER_NAMES, args.initial_spread * scales)
            },
            "mean_acceptance_fraction": float(np.mean(acceptance)),
            "acceptance_fraction_by_walker": [float(value) for value in acceptance],
            "parameter_names": list(PARAMETER_NAMES),
            "autocorrelation_time_steps": tau_summary,
            "retained_steps_over_max_tau": ratio,
            "autocorrelation_error": tau_error,
            "converged_by_50_tau_rule": bool(ratio is not None and ratio >= 50.0),
            "initialization": "walkers initialized around injected truth for local recovery",
        },
        "truth_curve_validation": truth_validation,
        "chi_square_comparison": {
            "truth_geometry_chi2": truth_chi2,
            "best_retained_posterior_sample_chi2": float(best_chi2),
            "truth_minus_best_chi2": float(truth_chi2 - best_chi2),
            "truth_geometry_chi2_per_dof": float(truth_chi2 / nu),
            "best_sample_chi2_per_dof": float(best_chi2 / nu),
            "positive_delta_means_best_sample_has_lower_chi2": True,
        },
        "posterior_quantiles": quantiles,
        "truth_inside_marginal_68_percent_interval": intervals_cover_truth,
        "best_retained_sample": {
            "log_probability": float(post_logp[best_index]),
            "chi2": float(best_chi2),
            "chi2_per_dof": float(best_chi2 / nu),
            "Fs": float(best_flux[0]),
            "Fbase": float(best_flux[1]),
            "parameters": {
                "t0_day": float(best[0]),
                "tE_days": float(np.exp(best[1])),
                "u0_lcbinint": float(best[2]),
                "q": float(np.exp(best[3])),
                "s": float(np.exp(best[4])),
                "alpha_lcbinint_deg": lc_alpha,
                "rho": float(np.exp(best[6])),
            },
        },
        "artifacts": {
            "chain_hdf5": str((output_dir / "chain.h5").resolve()),
            "chain_npz": str((output_dir / "chain.npz").resolve()),
            "corner_png": str((output_dir / "corner.png").resolve()),
            "trace_png": str((output_dir / "trace.png").resolve()),
            "lightcurve_png": str((output_dir / "lightcurve.png").resolve()),
        },
        "interpretation": (
            "Local injection-recovery result. A truth-centered start tests parameter "
            "recovery in this solution basin; it is not a global blind search."
        ),
    }
    np.savez_compressed(
        output_dir / "chain.npz",
        chain_z=chain_z,
        chain_phi=chain_phi,
        log_prob=log_prob,
        chi2=chi2_chain,
        plotted_chain=_plotted_chain(chain_phi),
        plotted_truth=truth_plotted,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-id", type=int, default=DEFAULT_EVENT_ID)
    parser.add_argument(
        "--steps", type=int, default=512, help="target total backend steps"
    )
    parser.add_argument("--burn", type=int, default=128)
    parser.add_argument("--walkers", type=int, default=32)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--initial-spread", type=float, default=INITIAL_SPREAD)
    parser.add_argument("--tol", type=float, default=MODEL_TOL)
    parser.add_argument("--reltol", type=float, default=MODEL_RELTOL)
    parser.add_argument("--source-bins", type=int)
    parser.add_argument(
        "--inverse-ray-grid",
        choices=("auto", "cartesian", "polar"),
        default="auto",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="calibrate once and reuse the same per-epoch plan in every worker",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.warmup:
        parser.error("standalone VBMicrolensing has no lcbinint warm-up plan")
    _configure_event(args.event_id)
    if args.output_dir is None:
        args.output_dir = OUTPUT_DEFAULT
    args.output_dir = args.output_dir.resolve()
    backend_path = args.output_dir / "chain.h5"
    warmup_plan_path = args.output_dir / "warmup_report.pkl"
    if backend_path.exists() and not args.resume:
        raise FileExistsError(
            f"{backend_path} already exists; pass --resume to continue it"
        )
    if args.resume and not backend_path.exists():
        raise FileNotFoundError(f"cannot resume: {backend_path} does not exist")

    if args.steps < 2 or not 0 <= args.burn < args.steps:
        parser.error("require steps >= 2 and 0 <= burn < steps")
    if args.walkers < 2 * len(PARAMETER_NAMES):
        parser.error("emcee red-blue moves require at least 2*ndim walkers")
    if args.processes < 1:
        parser.error("processes must be positive")
    if args.initial_spread <= 0.0:
        parser.error("--initial-spread must be positive")
    if args.tol < 0.0 or args.reltol < 0.0:
        parser.error("tol and reltol must be non-negative")
    if args.source_bins is not None and args.source_bins < 1:
        parser.error("--source-bins must be positive")

    native_path = Path(lcbinint._native.__file__).resolve()
    if BUILD.resolve() not in native_path.parents:
        raise RuntimeError(
            "This run must use the current checkout's build/ native extension; "
            f"got {native_path}"
        )

    times, flux, flux_error, gulls_truth_mag, truth, source = _load_inputs()
    center, scales, bounds = _center_and_scales(truth)
    truth_parameters = _gulls_to_lcbinint_truth(truth)
    curve = _new_curve(args.tol, args.reltol, args.source_bins, args.inverse_ray_grid)

    # Verify the GULLS-to-VBMicrolensing angle/sign conversion against the
    # complete noiseless magnification column before sampling the noisy data.
    t_start = time.perf_counter()
    automatic_truth_magnification = np.asarray(
        curve.magnification(times, truth_parameters), dtype=float
    )
    truth_diagnostics = curve.info(times, truth_parameters)
    truth_converged = np.asarray(truth_diagnostics.finite_source_converged, dtype=bool)
    truth_statuses = list(truth_diagnostics.statuses)
    truth_unconverged_indices = np.flatnonzero(~truth_converged)
    if not np.allclose(
        automatic_truth_magnification,
        np.asarray(truth_diagnostics.finite_source_magnifications, dtype=float),
        rtol=2.0e-12,
        atol=1.0e-12,
    ):
        raise AssertionError(
            "regular truth magnification disagrees with its diagnostic evaluation"
        )
    automatic_curve_seconds = float(time.perf_counter() - t_start)
    automatic_truth_flux, automatic_truth_chi2, automatic_truth_logdet = (
        _linear_flux_stats(automatic_truth_magnification, flux, flux_error)
    )
    automatic_curve_delta = automatic_truth_magnification - gulls_truth_mag

    warmup_report = None
    warmup_plan_sha256 = None
    warmup_magnification_seconds = 0.0
    if args.warmup:
        if args.resume:
            if not warmup_plan_path.is_file():
                raise FileNotFoundError(
                    f"cannot resume warm-up run: {warmup_plan_path} is missing"
                )
            with warmup_plan_path.open("rb") as handle:
                warmup_report = pickle.load(handle)
            curve.use_warmup_report(warmup_report, times)
        else:
            warmup_report = curve.warmup(times, truth_parameters, grid_timing_repeats=1)
            if not warmup_report.all_calibrated:
                raise RuntimeError("warm-up failed to calibrate every event epoch")
            args.output_dir.mkdir(parents=True, exist_ok=True)
            with warmup_plan_path.open("wb") as handle:
                pickle.dump(warmup_report, handle, protocol=pickle.HIGHEST_PROTOCOL)
        warmup_plan_sha256 = _sha256(warmup_plan_path)
        warmup_evaluation_started = time.perf_counter()
        truth_magnification = np.asarray(
            curve.magnification(times, truth_parameters), dtype=float
        )
        warmup_magnification_seconds = float(
            time.perf_counter() - warmup_evaluation_started
        )
        truth_curve_mode = "VBMicrolensing BinaryLightCurve"
    else:
        truth_magnification = automatic_truth_magnification
        truth_curve_mode = "VBMicrolensing BinaryLightCurve"

    truth_flux, truth_chi2, truth_logdet = _linear_flux_stats(
        truth_magnification, flux, flux_error
    )
    dof = len(times) - 2
    curve_delta = truth_magnification - gulls_truth_mag
    reference_magnification = (
        automatic_truth_magnification
        if warmup_report is None
        else np.asarray(warmup_report.reference, dtype=float)
    )
    reference_flux, reference_chi2, reference_logdet = _linear_flux_stats(
        reference_magnification, flux, flux_error
    )
    reference_delta = reference_magnification - gulls_truth_mag
    warmup_plan_reference_error = (
        np.zeros_like(reference_delta)
        if warmup_report is None
        else np.abs(truth_magnification - reference_magnification)
    )
    truth_validation = {
        "points": len(times),
        "tol": args.tol,
        "reltol": args.reltol,
        "source_bins": args.source_bins,
        "inverse_ray_grid": args.inverse_ray_grid,
        "truth_curve_mode": truth_curve_mode,
        "truth_curve_seconds": automatic_curve_seconds
        + (
            0.0
            if warmup_report is None
            else (float(warmup_report.elapsed_seconds) + warmup_magnification_seconds)
        ),
        "automatic_truth_curve_seconds": automatic_curve_seconds,
        "warmup_magnification_seconds": warmup_magnification_seconds,
        "automatic_mode_truth_fit_chi2": float(automatic_truth_chi2),
        "automatic_mode_truth_fit_Fs": float(automatic_truth_flux[0]),
        "automatic_mode_truth_fit_Fbase": float(automatic_truth_flux[1]),
        "automatic_mode_profiled_flux_logdet": float(automatic_truth_logdet),
        "automatic_mode_lcbinint_minus_gulls_truth_magnification_rmse": float(
            np.sqrt(np.mean(automatic_curve_delta * automatic_curve_delta))
        ),
        "warmup_reference_truth_fit_chi2": float(reference_chi2),
        "warmup_reference_truth_fit_Fs": float(reference_flux[0]),
        "warmup_reference_truth_fit_Fbase": float(reference_flux[1]),
        "warmup_reference_profiled_flux_logdet": float(reference_logdet),
        "warmup_reference_lcbinint_minus_gulls_truth_magnification_rmse": float(
            np.sqrt(np.mean(reference_delta * reference_delta))
        ),
        "warmup_reference_lcbinint_minus_gulls_truth_magnification_max_abs": float(
            np.max(np.abs(reference_delta))
        ),
        "warmup_plan_max_abs_from_reference": float(
            np.max(warmup_plan_reference_error)
        ),
        "warmup_plan_max_abs_allowed_by_reference_budget": float(
            np.max(
                np.asarray(
                    warmup_report.budget
                    if warmup_report is not None
                    else np.zeros_like(times),
                    dtype=float,
                )
            )
        ),
        "warmup": _warmup_summary(warmup_report),
        "warmup_plan_sha256": warmup_plan_sha256,
        "diagnostic_status_counts": {
            status: int(truth_statuses.count(status))
            for status in sorted(set(truth_statuses))
        },
        "finite_source_nonconverged_point_count": len(truth_unconverged_indices),
        "finite_source_nonconverged_indices_first_50": (
            truth_unconverged_indices[:50].astype(int).tolist()
        ),
        "lcbinint_minus_gulls_truth_magnification_rmse": float(
            np.sqrt(np.mean(curve_delta * curve_delta))
        ),
        "lcbinint_minus_gulls_truth_magnification_max_abs": float(
            np.max(np.abs(curve_delta))
        ),
        "lcbinint_minus_gulls_truth_magnification_p99_abs": float(
            np.quantile(np.abs(curve_delta), 0.99)
        ),
        "truth_fit_chi2": float(truth_chi2),
        "truth_fit_dof": int(dof),
        "truth_fit_chi2_per_dof": float(truth_chi2 / dof),
        "truth_fit_Fs": float(truth_flux[0]),
        "truth_fit_Fbase": float(truth_flux[1]),
        "profiled_flux_logdet": float(truth_logdet),
        "angle_conversion": {
            "gulls_u0": float(truth["u0"]),
            "gulls_alpha_deg": float(truth["alpha_deg"]),
            "lcbinint_u0": float(truth_parameters["u0"]),
            "lcbinint_alpha_deg": float(np.rad2deg(truth_parameters["alpha"])),
        },
    }
    if truth_validation["lcbinint_minus_gulls_truth_magnification_rmse"] > 1.0e-3:
        raise AssertionError(
            "injected geometry does not reproduce the GULLS magnification"
        )
    if warmup_report is None:
        if (
            truth_validation["lcbinint_minus_gulls_truth_magnification_max_abs"]
            > 1.0e-2
        ):
            raise AssertionError(
                "injected magnification mismatch exceeds the numerical tolerance"
            )
    else:
        reference_max = truth_validation[
            "warmup_reference_lcbinint_minus_gulls_truth_magnification_max_abs"
        ]
        if reference_max > 1.0e-2:
            raise AssertionError(
                "warm-up's self-converged reference does not reproduce GULLS"
            )
        reference_budget = np.asarray(warmup_report.budget, dtype=float)
        roundoff = (
            8.0 * np.finfo(float).eps * np.maximum(np.abs(reference_magnification), 1.0)
        )
        if np.any(warmup_plan_reference_error > reference_budget + roundoff):
            raise AssertionError(
                "warm-up plan exceeds its calibrated per-epoch error budget"
            )
    if not 0.85 <= truth_validation["truth_fit_chi2_per_dof"] <= 1.15:
        raise AssertionError(
            "truth geometry does not give a plausible noise-normalized chi-square"
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_path = output_dir / "truth_curve_validation.json"
    validation_path.write_text(
        json.dumps(truth_validation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    config_path = output_dir / "run_config.json"
    run_config = {
        "event_id": EVENT_ID,
        "engine": "VBMicrolensing.BinaryLightCurve",
        "vbm_module": str(Path(VBMicrolensing.__file__).resolve()),
        "vbm_module_sha256": _sha256(Path(VBMicrolensing.__file__).resolve()),
        "data_sha256": _sha256(DATA_PATH),
        "raw_gulls_sha256": _sha256(RAW_PATH),
        "lcbinint_branch": _git_value("branch", "--show-current"),
        "lcbinint_commit": _git_value("rev-parse", "HEAD"),
        "native_extension": str(native_path),
        "native_extension_sha256": _sha256(native_path),
        "tol": args.tol,
        "reltol": args.reltol,
        "walkers": args.walkers,
        "burn": args.burn,
        "processes": args.processes,
        "seed": args.seed,
        "initial_spread": args.initial_spread,
        "initial_walker_sigma_in_model_coordinates": (
            args.initial_spread * scales
        ).tolist(),
        "flux_error_scale": 1.0,
        "parameter_names": list(PARAMETER_NAMES),
        "move": "70% DEMove + 30% StretchMove(a=2)",
        "center": center.tolist(),
        "scales": scales.tolist(),
        "bounds": bounds.tolist(),
        "n_points": len(times),
        "warmup_enabled": bool(args.warmup),
        "warmup_plan_sha256": warmup_plan_sha256,
    }
    if args.source_bins is not None or args.inverse_ray_grid != "auto":
        run_config["source_bins"] = args.source_bins
        run_config["inverse_ray_grid"] = args.inverse_ray_grid

    if backend_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"{backend_path} already exists; pass --resume to continue it"
            )
        if not config_path.is_file():
            raise ValueError("cannot resume: run_config.json is missing")
        existing_config = json.loads(config_path.read_text(encoding="utf-8"))
        if existing_config != run_config:
            raise ValueError(
                "cannot resume with changed input, model, or sampler settings"
            )
        backend = RetryingHDFBackend(str(backend_path))
        if backend.iteration == 0:
            raise ValueError("cannot resume an empty HDF backend")
        initial_state = backend.get_last_sample()
        current_steps = int(backend.iteration)
    else:
        if args.resume:
            raise FileNotFoundError(f"cannot resume: {backend_path} does not exist")
        config_path.write_text(
            json.dumps(run_config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        backend = RetryingHDFBackend(str(backend_path))
        backend.reset(args.walkers, len(PARAMETER_NAMES))
        rng = np.random.default_rng(args.seed)
        initial_state = rng.normal(
            0.0,
            args.initial_spread,
            size=(args.walkers, len(PARAMETER_NAMES)),
        )
        current_steps = 0

    if current_steps > args.steps:
        raise ValueError(
            f"backend already has {current_steps} steps, above requested target {args.steps}"
        )
    remaining = args.steps - current_steps
    print(
        f"native: {native_path}\n"
        f"branch/commit: {_git_value('branch', '--show-current')} / "
        f"{_git_value('rev-parse', 'HEAD')}\n"
        f"input: {DATA_PATH} ({len(times)} points; sha256={_sha256(DATA_PATH)})\n"
        f"truth mapping: u0={truth_parameters['u0']:.6g}, "
        f"alpha={np.rad2deg(truth_parameters['alpha']):.6f} deg\n"
        f"truth validation: mag RMSE={truth_validation['lcbinint_minus_gulls_truth_magnification_rmse']:.3g}, "
        f"chi2/nu={truth_validation['truth_fit_chi2_per_dof']:.4f}; "
        "supplied errors fixed at scale 1\n"
        f"model tol/reltol={args.tol:g}/{args.reltol:g}; "
        f"source_bins={args.source_bins or 'auto'}, grid={args.inverse_ray_grid}; "
        f"warmup={args.warmup}; "
        f"warmup_plan_sha256={warmup_plan_sha256 or 'none'}; "
        f"emcee={emcee.__version__}; walkers={args.walkers}; "
        f"steps={current_steps}->{args.steps}; workers={args.processes}; "
        f"remaining={remaining}; seed={args.seed}; resume={args.resume}",
        flush=True,
    )

    moves = [
        (emcee.moves.DEMove(), 0.7),
        (emcee.moves.StretchMove(a=2.0), 0.3),
    ]
    t_start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.processes,
        mp_context=mp.get_context("spawn"),
        initializer=_initialize_worker,
        initargs=(
            times,
            flux,
            flux_error,
            center,
            scales,
            bounds,
            args.tol,
            args.reltol,
            args.source_bins,
            args.inverse_ray_grid,
            warmup_report,
        ),
    ) as pool:
        sampler = emcee.EnsembleSampler(
            args.walkers,
            len(PARAMETER_NAMES),
            _log_probability,
            pool=pool,
            moves=moves,
            backend=backend,
            blobs_dtype=float,
        )
        if remaining:
            for step, _state in enumerate(
                sampler.sample(initial_state, iterations=remaining, progress=False),
                start=current_steps + 1,
            ):
                if step == current_steps + 1 or step % 16 == 0 or step == args.steps:
                    acceptance = float(np.mean(sampler.acceptance_fraction))
                    print(
                        f"step {step}/{args.steps}; mean acceptance={acceptance:.3f}; "
                        f"elapsed={time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )

    chain_z = np.asarray(backend.get_chain(), dtype=float)
    log_prob = np.asarray(backend.get_log_prob(), dtype=float)
    chi2_chain = np.asarray(backend.get_blobs(), dtype=float)
    if chi2_chain.ndim == 3:
        chi2_chain = chi2_chain[..., 0]
    acceptance = np.asarray(sampler.acceptance_fraction, dtype=float)
    summary = _build_summary(
        args=args,
        times=times,
        flux=flux,
        flux_error=flux_error,
        truth=truth,
        source=source,
        center=center,
        scales=scales,
        chain_z=chain_z,
        log_prob=log_prob,
        chi2_chain=chi2_chain,
        acceptance=acceptance,
        curve=curve,
        output_dir=output_dir,
    )
    summary["sampler"]["backend_iteration"] = int(backend.iteration)
    summary["sampler"]["sampling_elapsed_seconds_this_invocation"] = float(
        time.perf_counter() - t_start
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        "posterior:",
        json.dumps(summary["posterior_quantiles"], sort_keys=True),
        flush=True,
    )
    print(
        f"autocorrelation ratio={summary['sampler']['retained_steps_over_max_tau']}; "
        f"50-tau convergence={summary['sampler']['converged_by_50_tau_rule']}",
        flush=True,
    )
    print(f"summary: {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
