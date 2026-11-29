#!/usr/bin/env python3
"""Plot read-only corner and trace snapshots from an active Roman chain."""

from __future__ import annotations

import argparse
import importlib.util
import json
import site
import sys
import time
from pathlib import Path

for _site_path in [*site.getsitepackages(), site.getusersitepackages()]:
    if _site_path and _site_path not in sys.path:
        sys.path.append(_site_path)

import emcee
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PARAMETER_NAMES = (
    "t0_day",
    "log_tE",
    "u0_lcbinint",
    "log_q",
    "log_s",
    "alpha_lcbinint_rad",
    "log_rho",
)


def _read_snapshot(path: Path, retries: int = 20) -> tuple[int, np.ndarray, np.ndarray]:
    """Read one complete backend state, retrying around active HDF5 writes."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with h5py.File(path, "r") as handle:
                group = handle["mcmc"]
                iteration = int(group.attrs["iteration"])
                if iteration < 1:
                    raise ValueError("the emcee backend has no stored samples")
                chain = np.asarray(group["chain"][:iteration], dtype=float)
                accepted = np.asarray(group["accepted"], dtype=float)
                if chain.shape[0] != iteration:
                    raise ValueError(
                        f"backend iteration {iteration} does not match stored chain "
                        f"length {chain.shape[0]}"
                    )
                return iteration, chain, accepted
        except (OSError, KeyError, ValueError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(0.25)
    raise RuntimeError(f"could not read a consistent HDF5 snapshot: {last_error}")


def _load_corner_plotter():
    path = ROOT / "tests/diagnostics/plot_roman_9910003_emcee.py"
    spec = importlib.util.spec_from_file_location("roman_emcee_plotter", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load plotting helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-id", type=int, default=9910005)
    parser.add_argument("--chain-dir", type=Path)
    parser.add_argument("--burn", type=int)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()

    event_dir = ROOT / f"data/events/roman-{args.event_id}"
    chain_dir = (
        args.chain_dir.resolve()
        if args.chain_dir is not None
        else event_dir / "emcee_warmup"
    )
    config_path = chain_dir / "run_config.json"
    truth_path = event_dir / "truth.json"
    chain_path = chain_dir / "chain.h5"
    for path in (config_path, truth_path, chain_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    if int(config["event_id"]) != args.event_id:
        raise ValueError("run_config event_id does not match --event-id")
    burn = int(config.get("burn", 128) if args.burn is None else args.burn)
    iteration, chain_z, accepted = _read_snapshot(chain_path)
    if chain_z.shape[2] != len(PARAMETER_NAMES):
        raise ValueError(f"unexpected chain shape: {chain_z.shape}")
    if not 0 <= burn < iteration:
        raise ValueError(
            f"need at least one post-burn sample; burn={burn}, iteration={iteration}"
        )

    center = np.asarray(config["center"], dtype=float)
    scales = np.asarray(config["scales"], dtype=float)
    if center.shape != (len(PARAMETER_NAMES),) or scales.shape != center.shape:
        raise ValueError("run_config center/scales do not match the parameter list")
    chain_phi = center[None, None, :] + scales[None, None, :] * chain_z
    plotted = np.empty_like(chain_phi)
    plotted[..., 0] = chain_phi[..., 0]
    plotted[..., 1] = np.exp(chain_phi[..., 1])
    plotted[..., 2] = chain_phi[..., 2]
    plotted[..., 3] = chain_phi[..., 3] / np.log(10.0)
    plotted[..., 4] = np.exp(chain_phi[..., 4])
    plotted[..., 5] = np.rad2deg(chain_phi[..., 5])
    plotted[..., 6] = chain_phi[..., 6] / np.log(10.0)

    truth_alpha_deg = (180.0 - float(truth["alpha_deg"])) % 360.0
    if truth_alpha_deg >= 180.0:
        truth_alpha_deg -= 360.0
    plotted_truth = np.asarray(
        [
            float(truth["t0_day"]),
            float(truth["tE_days"]),
            -float(truth["u0"]),
            np.log10(float(truth["planet_q"])),
            float(truth["planet_s"]),
            truth_alpha_deg,
            np.log10(float(truth["rho"])),
        ],
        dtype=float,
    )

    tau_values: dict[str, float] | None = None
    ratio: float | None = None
    try:
        tau = np.asarray(
            emcee.autocorr.integrated_time(chain_phi, tol=0, quiet=True),
            dtype=float,
        )
        if np.all(np.isfinite(tau)) and np.all(tau > 0.0):
            tau_values = {
                name: float(value) for name, value in zip(PARAMETER_NAMES, tau)
            }
            ratio = float((iteration - burn) / np.max(tau))
    except (emcee.autocorr.AutocorrError, ValueError, FloatingPointError):
        pass

    mean_acceptance = float(np.mean(accepted / iteration))
    summary = {
        "sampler": {
            "autocorrelation_time_steps": tau_values,
            "retained_steps_over_max_tau": ratio,
            "mean_acceptance_fraction": mean_acceptance,
            "converged_by_50_tau_rule": bool(ratio is not None and ratio >= 50.0),
        }
    }

    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else chain_dir / "interim"
    )
    output_dir = output_root / f"step_{iteration:06d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "chain_snapshot.npz",
        chain_z=chain_z,
        plotted_chain=plotted,
        plotted_truth=plotted_truth,
    )

    plotter = _load_corner_plotter()
    plotter._configure_event(args.event_id)
    corner_path = plotter._plot_corner(
        plotted[burn:], plotted_truth, summary, output_dir
    )
    trace_path = plotter._plot_trace(plotted, burn, plotted_truth, summary, output_dir)
    snapshot = {
        "event_id": args.event_id,
        "backend_path": str(chain_path.resolve()),
        "backend_iteration": iteration,
        "burn_discarded": burn,
        "retained_steps": iteration - burn,
        "walkers": int(chain_z.shape[1]),
        "mean_acceptance_fraction": mean_acceptance,
        "autocorrelation_time_steps": tau_values,
        "retained_steps_over_max_tau": ratio,
        "data_sha256": config.get("data_sha256"),
        "corner_png": str(corner_path.resolve()),
        "trace_png": str(trace_path.resolve()),
    }
    (output_dir / "snapshot.json").write_text(
        json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "plot_context.md").write_text(
        f"""# Roman {args.event_id} interim emcee diagnostics

- Source chain: {chain_path.resolve()}
- Snapshot iteration: {iteration} ({chain_z.shape[1]} walkers)
- Burn discarded: {burn}; retained: {iteration - burn} steps per walker
- Mean acceptance fraction: {mean_acceptance:.3f}
- Retained/max autocorrelation time: {ratio if ratio is not None else "unavailable"}
- The plot is a finite-chain diagnostic. Its contours are provisional and do not establish posterior convergence.
- Sampling-coordinate transformations and plot styling are shared with `plot_roman_9910003_emcee.py`.
- Exact sample snapshot: `chain_snapshot.npz`; metadata: `snapshot.json`.
""",
        encoding="utf-8",
    )
    print(f"snapshot: step {iteration}; retained steps/walker={iteration - burn}")
    print(f"corner: {corner_path}")
    print(f"trace: {trace_path}")
    print(f"retained/max tau: {ratio if ratio is not None else 'unavailable'}")


if __name__ == "__main__":
    main()
