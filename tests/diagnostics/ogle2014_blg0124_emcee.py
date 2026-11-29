#!/usr/bin/env python3
"""Run a reproducible emcee fit to the OGLE I-band OGLE-2014-BLG-0124 data.

Run from the repository root with, for example::

    python -S tests/diagnostics/ogle2014_blg0124_emcee.py --steps 256 --processes 8

The script deliberately imports the native extension from ``build/`` and
checks that it is the one loaded.  The published Udalski angle is converted to
lcbinint's source-trajectory convention before model evaluation:
``alpha_lcbinint = -alpha_Udalski``.

The photometric error rescaling is sampled as an offset from its conditional
RMS.  This keeps the narrow log(f_err) conditional distribution centered as
the geometry changes while preserving the same log-flat prior.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import site
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
DATA_PATH = ROOT / "data/events/OGLE-2014-BLG-0124L/UID_0302567_PLC_001.tbl"
OUTPUT_DEFAULT = ROOT / "data/events/OGLE-2014-BLG-0124L/emcee"

# ``-S`` keeps an editable site-package entry from selecting an old extension.
# Add the active interpreter's package directories explicitly, then put this
# checkout's just-built package ahead of every installed copy.
for _site_path in [*site.getsitepackages(), site.getusersitepackages()]:
    if _site_path and _site_path not in sys.path:
        sys.path.append(_site_path)
sys.path.insert(0, str(BUILD))

import emcee
import numpy as np
from astropy.table import Table

import lcbinint


PARAMETER_NAMES = (
    "t0",
    "log_tE",
    "u0",
    "log_q",
    "log_s",
    "alpha_Udalski_rad",
    "log_rho",
    "piEN",
    "piEE",
    "log_f_err_offset_from_rms",
)
PHYSICAL_PARAMETER_NAMES = PARAMETER_NAMES[:-1] + ("log_f_err",)

# Udalski et al. (2015), OGLE-only u0>0 solution (Table 3).  This is an
# initialization point from a model that includes lens orbital motion; this
# run intentionally omits that motion, like the microJAX application.
REFERENCE_CENTER = np.asarray(
    [
        6836.170,
        np.log(131.1),
        0.2099,
        np.log(0.752e-3),
        np.log(0.9260),
        np.deg2rad(78.514),
        np.log(1.60e-3),
        0.0179,
        0.1077,
        0.0,  # Center of the log(f_err) offset coordinate.
    ],
    dtype=float,
)

# Scales are the OGLE-only 1-sigma errors from Udalski et al. Table 3,
# expressed in the sampled coordinates.  The last coordinate is the log error
# scale offset from its conditional RMS; its expected width is 1/sqrt(2*nu).
REFERENCE_SCALES = np.asarray(
    [
        0.051,
        9.7 / 131.1,
        0.0197,
        0.092 / 0.752,
        0.0096 / 0.9260,
        np.deg2rad(0.183),
        0.46 / 1.60,
        0.0122,
        0.0233,
        1.0 / np.sqrt(2.0 * (8369 - 2)),
    ],
    dtype=float,
)

# Broad bounds retain the u0>0 branch and the local planetary solution while
# preventing invalid or irrelevant parameter regions from dominating this
# short, event-specific ensemble run.  The first nine physical coordinates
# have uniform priors within these bounds; log(f_err) has a separate uniform
# prior and is checked after applying its conditional-RMS offset.
PHI_BOUNDS = np.asarray(
    [
        [6830.0, 6845.0],
        [np.log(40.0), np.log(250.0)],
        [0.01, 0.8],
        [np.log(1.0e-5), np.log(5.0e-2)],
        [np.log(0.5), np.log(1.5)],
        [0.0, np.pi],
        [np.log(1.0e-5), np.log(2.0e-2)],
        [-0.3, 0.3],
        [-0.2, 0.4],
        [np.log(0.5), np.log(5.0)],
    ],
    dtype=float,
)

MAG_ZEROPOINT = 18.0
REFERENCE_EPOCH = 6842.0
SKY_RA = "18:02:29.21"
SKY_DEC = "-28:23:46.5"
LINEAR_LIMB_DARKENING_U_I = 0.53

_WORKER = {}


def _native_curve(tol: float, reltol: float):
    sky = lcbinint.obs.SkyCoord(SKY_RA, SKY_DEC)
    model = lcbinint.Model(parallax=True, sky=sky, t_ref=REFERENCE_EPOCH)
    options = lcbinint.Options(
        coordinates="vbm", tol=tol, reltol=reltol
    )
    return lcbinint.LightCurve(
        model=model,
        options=options,
        limb_darkening=lcbinint.LimbDarkening.linear(
            LINEAR_LIMB_DARKENING_U_I
        ),
    )


def _model_parameters(phi: np.ndarray) -> dict[str, float]:
    # Udalski's alpha is the counterclockwise angle from the relative proper
    # motion to the star-to-planet axis.  lcbinint measures source motion from
    # the binary axis, so the signed angle is reversed.
    alpha_udalski = float(phi[5])
    return {
        "t0": float(phi[0]),
        "tE": float(np.exp(phi[1])),
        "u0": float(phi[2]),
        "q": float(np.exp(phi[3])),
        "s": float(np.exp(phi[4])),
        "alpha": -alpha_udalski,
        "rho": float(np.exp(phi[6])),
        "piEN": float(phi[7]),
        "piEE": float(phi[8]),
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


def _load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    table = Table.read(DATA_PATH, format="ascii.ipac")
    jd = np.asarray(table["JD"], dtype=float)
    magnitude = np.asarray(table["RELATIVE_MAGNITUDE"], dtype=float)
    magnitude_error = np.asarray(table["MAGNITUDE_UNCERTAINTY"], dtype=float)
    if not (len(jd) == len(magnitude) == len(magnitude_error) == 8369):
        raise ValueError("expected exactly 8369 OGLE I-band measurements")
    if not np.all(np.isfinite(jd + magnitude + magnitude_error)):
        raise ValueError("the photometry contains non-finite values")
    if np.any(magnitude_error <= 0.0):
        raise ValueError("photometric uncertainties must be positive")

    # Work in HJD' = HJD - 2450000, as in the event-fit literature.  An
    # arbitrary common magnitude zero point cancels after fitting the linear
    # source and baseline fluxes; I=18 is used to match Udalski's convention.
    times = jd - 2450000.0
    flux = np.power(10.0, -0.4 * (magnitude - MAG_ZEROPOINT))
    flux_error = 0.4 * np.log(10.0) * flux * magnitude_error
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    return times, flux, flux_error, digest


def _initialize_worker(
    times: np.ndarray,
    flux: np.ndarray,
    flux_error: np.ndarray,
    center: np.ndarray,
    scales: np.ndarray,
    bounds: np.ndarray,
    tol: float,
    reltol: float,
) -> None:
    global _WORKER
    native_path = Path(lcbinint._native.__file__).resolve()
    if BUILD.resolve() not in native_path.parents:
        raise RuntimeError(f"loaded non-local lcbinint extension: {native_path}")
    _WORKER = {
        "times": times,
        "flux": flux,
        "flux_error": flux_error,
        "center": center,
        "scales": scales,
        "bounds": bounds,
        "curve": _native_curve(tol, reltol),
        "nu": len(times) - 2,
        "log_norm": -0.5 * float(
            np.sum(np.log(2.0 * np.pi * np.square(flux_error)))
        ),
    }


def _log_probability(z: np.ndarray) -> tuple[float, float]:
    phi = _WORKER["center"] + _WORKER["scales"] * np.asarray(z, dtype=float)
    bounds = _WORKER["bounds"]
    if np.any(phi[:9] <= bounds[:9, 0]) or np.any(phi[:9] >= bounds[:9, 1]):
        return -np.inf, np.nan
    try:
        magnification = np.asarray(
            _WORKER["curve"].magnification(
                _WORKER["times"], _model_parameters(phi)
            ),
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

    # Sample f_err relative to its conditional RMS so a geometry proposal does
    # not leave the narrow f_err posterior behind.  The transformation from
    # log(f_err) to this offset has unit Jacobian and preserves the 1/f_err prior.
    nu = _WORKER["nu"]
    log_f_err = 0.5 * np.log(chi2 / nu) + float(phi[9])
    if log_f_err <= bounds[9, 0] or log_f_err >= bounds[9, 1]:
        return -np.inf, np.nan
    f_err = float(np.exp(log_f_err))
    log_probability = float(
        _WORKER["log_norm"]
        - 0.5 * chi2 / (f_err * f_err)
        - nu * log_f_err
        - 0.5 * logdet
    )
    return log_probability, chi2


def _quantiles(values: np.ndarray) -> dict[str, float]:
    q16, q50, q84 = np.quantile(np.asarray(values, dtype=float), [0.16, 0.5, 0.84])
    return {
        "q16": float(q16),
        "median": float(q50),
        "q84": float(q84),
        "minus": float(q50 - q16),
        "plus": float(q84 - q50),
    }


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--burn", type=int, default=64)
    parser.add_argument("--walkers", type=int, default=24)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument(
        "--move",
        choices=("stretch", "de", "de-stretch"),
        default="stretch",
        help="ensemble proposal: stretch, differential evolution, or a mixture",
    )
    parser.add_argument("--tol", type=float, default=1.0e-4)
    parser.add_argument("--reltol", type=float, default=1.0e-4)
    parser.add_argument(
        "--initial-chain",
        type=Path,
        default=None,
        help="seed geometry walkers from the last step of an earlier chain",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()

    if args.steps < 2 or not 0 <= args.burn < args.steps:
        parser.error("require steps >= 2 and 0 <= burn < steps")
    if args.walkers < 2 * len(PARAMETER_NAMES):
        parser.error("emcee's red-blue moves require at least 2*ndim walkers")
    if args.processes < 1:
        parser.error("processes must be positive")
    if not DATA_PATH.is_file():
        parser.error(f"OGLE light-curve file is missing: {DATA_PATH}")

    native_path = Path(lcbinint._native.__file__).resolve()
    if BUILD.resolve() not in native_path.parents:
        raise RuntimeError(
            "This run must use the current checkout's build/lcbinint native "
            f"extension; got {native_path}"
        )

    times, flux, flux_error, data_sha256 = _load_data()
    center = REFERENCE_CENTER.copy()
    scales = REFERENCE_SCALES.copy()
    nu = len(times) - 2

    # Set the reference geometry and initialize the relative scale coordinate
    # at its conditional RMS, which is zero in the sampled offset coordinate.
    seed_curve = _native_curve(args.tol, args.reltol)
    seed_parameters = _model_parameters(center)
    seed_magnification = np.asarray(
        seed_curve.magnification(times, seed_parameters), dtype=float
    )
    seed_flux, seed_chi2, seed_logdet = _linear_flux_stats(
        seed_magnification, flux, flux_error
    )
    center[9] = 0.0

    # Independently check the custom f_err likelihood's f_err-marginalized
    # geometry term against lcbinint's native fused likelihood implementation.
    native_marginal = seed_curve.light_curve_log_likelihood_batch(
        times,
        flux,
        flux_error,
        [seed_parameters],
        distribution="gaussian",
        flux_mode="marginalize",
    )["log_likelihood"][0]
    custom_marginal = -0.5 * nu * np.log(seed_chi2) - 0.5 * seed_logdet
    if not np.isclose(native_marginal, custom_marginal, rtol=2.0e-10, atol=2.0e-8):
        raise AssertionError(
            "custom likelihood does not match lcbinint's native marginalized "
            f"likelihood: {custom_marginal} vs {native_marginal}"
        )

    # Use the original OGLE-only uncertainties to scale a local ensemble. The
    # actual priors are the broad bounds above, not these initialization scales.
    rng = np.random.default_rng(args.seed)
    if args.initial_chain is None:
        initial = rng.normal(
            0.0, 0.45, size=(args.walkers, len(PARAMETER_NAMES))
        )
    else:
        previous = np.load(args.initial_chain)
        previous_phi = np.asarray(previous["chain_phi"], dtype=float)
        if previous_phi.ndim != 3 or previous_phi.shape[-1] < 9:
            raise ValueError(
                "initial chain must contain at least the first nine physical parameters"
            )
        last_geometry = previous_phi[-1, :, :9]
        if last_geometry.shape[0] != args.walkers:
            indices = rng.choice(last_geometry.shape[0], args.walkers, replace=True)
            last_geometry = last_geometry[indices]
        initial = np.zeros((args.walkers, len(PARAMETER_NAMES)), dtype=float)
        initial[:, :9] = (
            last_geometry - center[None, :9]
        ) / scales[None, :9]
        initial[:, 9] = rng.normal(0.0, 0.45, size=args.walkers)

    # Avoid oversubscribing BLAS in each independent native worker process.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(
        f"lcbinint native: {native_path}\n"
        f"data: {DATA_PATH} ({len(times)} points; sha256={data_sha256})\n"
        f"angle map: alpha_lcbinint = -alpha_Udalski; "
        f"initial alpha_lcbinint={np.rad2deg(seed_parameters['alpha']):.6f} deg\n"
        f"initial f_err={np.sqrt(seed_chi2/nu):.6f}; "
        f"native likelihood cross-check delta={native_marginal-custom_marginal:.3g}\n"
        f"emcee: {emcee.__version__}; walkers={args.walkers}; "
        f"steps={args.steps}; move={args.move}; workers={args.processes}; "
        f"seed={args.seed}; "
        f"initial_chain={args.initial_chain}",
        flush=True,
    )

    if args.move == "stretch":
        moves = emcee.moves.StretchMove(a=2.0)
        move_description = "StretchMove(a=2)"
    elif args.move == "de":
        moves = emcee.moves.DEMove()
        move_description = "DEMove(default gamma0)"
    else:
        moves = [
            (emcee.moves.DEMove(), 0.7),
            (emcee.moves.StretchMove(a=2.0), 0.3),
        ]
        move_description = "DEMove(0.7) + StretchMove(a=2, 0.3)"

    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.processes,
        mp_context=context,
        initializer=_initialize_worker,
        initargs=(
            times,
            flux,
            flux_error,
            center,
            scales,
            PHI_BOUNDS,
            args.tol,
            args.reltol,
        ),
    ) as pool:
        sampler = emcee.EnsembleSampler(
            args.walkers,
            len(PARAMETER_NAMES),
            _log_probability,
            pool=pool,
            moves=moves,
            blobs_dtype=float,
        )
        state = initial
        for step, state in enumerate(
            sampler.sample(state, iterations=args.steps, progress=False), start=1
        ):
            if step == 1 or step % 16 == 0 or step == args.steps:
                acceptance = float(np.mean(sampler.acceptance_fraction))
                print(
                    f"step {step}/{args.steps}; mean acceptance={acceptance:.3f}; "
                    f"elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )

    chain_z = sampler.get_chain()
    log_prob = sampler.get_log_prob()
    chi2_chain = np.asarray(sampler.get_blobs(), dtype=float)
    if chi2_chain.ndim == 3:
        chi2_chain = chi2_chain[..., 0]
    chain_phi = np.empty_like(chain_z)
    chain_phi[:, :, :9] = (
        center[None, None, :9] + scales[None, None, :9] * chain_z[:, :, :9]
    )
    chain_phi[:, :, 9] = (
        0.5 * np.log(chi2_chain / nu) + scales[9] * chain_z[:, :, 9]
    )
    post_phi = chain_phi[args.burn :].reshape(-1, len(PARAMETER_NAMES))
    post_logp = log_prob[args.burn :].reshape(-1)
    post_chi2 = chi2_chain[args.burn :].reshape(-1)
    best = post_phi[int(np.argmax(post_logp))]

    summaries = {
        "t0_HJD_prime_days": _quantiles(post_phi[:, 0]),
        "tE_days": _quantiles(np.exp(post_phi[:, 1])),
        "u0_positive": _quantiles(post_phi[:, 2]),
        "q_planet_host": _quantiles(np.exp(post_phi[:, 3])),
        "s_Einstein_radii": _quantiles(np.exp(post_phi[:, 4])),
        "alpha_Udalski_deg": _quantiles(np.rad2deg(post_phi[:, 5])),
        "alpha_lcbinint_deg": _quantiles(-np.rad2deg(post_phi[:, 5])),
        "rho": _quantiles(np.exp(post_phi[:, 6])),
        "piEN": _quantiles(post_phi[:, 7]),
        "piEE": _quantiles(post_phi[:, 8]),
        "f_err": _quantiles(np.exp(post_phi[:, 9])),
    }

    # Diagnostics are reported but not used as a convergence claim.
    try:
        if args.steps < 50:
            raise RuntimeError("chain too short for an autocorrelation estimate")
        tau = np.asarray(
            emcee.autocorr.integrated_time(chain_phi, tol=0, quiet=True),
            dtype=float,
        )
        if not np.all(np.isfinite(tau)) or np.any(tau <= 0.0):
            raise RuntimeError("autocorrelation estimate is non-finite")
        tau_summary = {
            name: float(value)
            for name, value in zip(PHYSICAL_PARAMETER_NAMES, tau)
        }
        post_steps = args.steps - args.burn
        max_tau = float(np.max(tau))
        chain_length_multiple = float(post_steps / max_tau)
    except Exception as error:  # emcee may reject a chain shorter than its tau.
        tau_summary = None
        chain_length_multiple = None
        tau_error = f"{type(error).__name__}: {error}"
    else:
        tau_error = None

    best_parameters = _model_parameters(best)
    best_curve = np.asarray(seed_curve.magnification(times, best_parameters), dtype=float)
    best_flux, best_chi2, _ = _linear_flux_stats(best_curve, flux, flux_error)
    sampled_best_chi2 = float(post_chi2[int(np.argmax(post_logp))])
    if not np.isclose(best_chi2, sampled_best_chi2, rtol=2.0e-7, atol=1.0e-6):
        raise AssertionError("stored chi-square blob disagrees with native reevaluation")
    best_f_err = float(np.exp(best[9]))
    summary = {
        "repository": {
            "root": str(ROOT),
            "branch": _git_value("branch", "--show-current"),
            "commit": _git_value("rev-parse", "HEAD"),
            "native_extension": str(native_path),
        },
        "input": {
            "path": str(DATA_PATH),
            "sha256": data_sha256,
            "points": len(times),
            "filter": "OGLE-IV I (Generic)",
            "time": "HJD - 2450000 (days)",
            "HJD_prime_min": float(np.min(times)),
            "HJD_prime_max": float(np.max(times)),
        },
        "model": {
            "lens": "binary",
            "parallax": "annual Earth parallax",
            "lens_orbital_motion": False,
            "u0_branch": "positive",
            "coordinates": "vbm",
            "alpha_conversion": "alpha_lcbinint = -alpha_Udalski",
            "t_ref_HJD_prime": REFERENCE_EPOCH,
            "sky_ra": SKY_RA,
            "sky_dec": SKY_DEC,
            "limb_darkening": {
                "law": "linear",
                "u_I": LINEAR_LIMB_DARKENING_U_I,
                "reference": "Udalski et al. 2015, OGLE I-band",
            },
            "tol": args.tol,
            "reltol": args.reltol,
            "flux_model": "(A - 1) * Fs + Fbase",
            "flux_magnitude_zero_point": MAG_ZEROPOINT,
            "flux_error_conversion": "0.4 * ln(10) * flux * sigma_mag",
            "flux_parameters": "analytically marginalized with flat priors",
            "f_err_prior": "uniform in log(f_err), bounded 0.5 to 5",
            "f_err_sampling_coordinate": (
                "log(f_err) - 0.5*log(chi2/(N-2)); unit-Jacobian reparameterization"
            ),
            "geometry_priors": (
                "uniform in (t0, log_tE, u0, log_q, log_s, alpha, log_rho, "
                "piEN, piEE) "
                "within the physical bounds"
            ),
        },
        "sampler": {
            "name": "emcee",
            "version": emcee.__version__,
            "move": move_description,
            "walkers": args.walkers,
            "steps": args.steps,
            "burn_in_discarded": args.burn,
            "retained_steps": args.steps - args.burn,
            "seed": args.seed,
            "processes": args.processes,
            "mean_acceptance_fraction": float(np.mean(sampler.acceptance_fraction)),
            "acceptance_fraction_by_walker": [
                float(value) for value in sampler.acceptance_fraction
            ],
            "autocorrelation_time_steps": tau_summary,
            "retained_steps_over_max_tau": chain_length_multiple,
            "autocorrelation_error": tau_error,
            "converged": bool(
                chain_length_multiple is not None and chain_length_multiple >= 50.0
            ),
            "interpretation": "pilot run; convergence requires independent diagnostics",
        },
        "initial_reference_fit": {
            "chi2_per_dof": float(seed_chi2 / nu),
            "f_err_mle": float(np.sqrt(seed_chi2 / nu)),
            "source_flux": float(seed_flux[0]),
            "baseline_flux": float(seed_flux[1]),
            "native_marginal_likelihood": float(native_marginal),
            "custom_native_likelihood_difference": float(
                custom_marginal - native_marginal
            ),
        },
        "initial_chain": (
            None if args.initial_chain is None else str(args.initial_chain.resolve())
        ),
        "posterior_quantiles": summaries,
        "best_retained_sample": {
            **{
                "t0": float(best[0]),
                "tE": float(np.exp(best[1])),
                "u0": float(best[2]),
                "q": float(np.exp(best[3])),
                "s": float(np.exp(best[4])),
                "alpha_Udalski_deg": float(np.rad2deg(best[5])),
                "alpha_lcbinint_deg": float(-np.rad2deg(best[5])),
                "rho": float(np.exp(best[6])),
                "piEN": float(best[7]),
                "piEE": float(best[8]),
                "f_err": best_f_err,
                "chi2_per_dof_at_best_geometry": float(best_chi2 / nu),
                "source_flux": float(best_flux[0]),
                "baseline_flux": float(best_flux[1]),
            }
        },
        "wall_seconds": float(time.perf_counter() - t_start),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "chain.npz",
        chain_z=chain_z,
        chain_phi=chain_phi,
        chi2=chi2_chain,
        log_prob=log_prob,
        parameter_names=np.asarray(PHYSICAL_PARAMETER_NAMES),
        sampled_parameter_names=np.asarray(PARAMETER_NAMES),
        center=center,
        scales=scales,
        bounds=PHI_BOUNDS,
        seed=np.asarray(args.seed),
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"saved: {args.output_dir / 'chain.npz'}", flush=True)
    print(f"saved: {args.output_dir / 'summary.json'}", flush=True)
    print(json.dumps(summary["posterior_quantiles"], indent=2, ensure_ascii=False))
    print(
        "mean acceptance fraction = "
        f"{summary['sampler']['mean_acceptance_fraction']:.3f}; "
        f"converged={summary['sampler']['converged']}"
    )


if __name__ == "__main__":
    main()
