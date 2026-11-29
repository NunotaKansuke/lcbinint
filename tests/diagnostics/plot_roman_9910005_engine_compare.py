#!/usr/bin/env python3
"""Make minimal corner and trace plots for the live native and VBM chains."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVENT_DIR = ROOT / "data/events/roman-9910005"
NATIVE_DIR_DEFAULT = EVENT_DIR / "emcee_warmup"
VBM_DIR_DEFAULT = EVENT_DIR / "emcee_vbm"
OUTPUT_DIR_DEFAULT = EVENT_DIR / "emcee_engine_compare"

PLOT_LABELS = (
    r"$t_0$ [day]",
    r"$t_E$ [day]",
    r"$u_0$",
    r"$\log_{10}q$",
    r"$s$",
    r"$\alpha$ [deg]",
    r"$\log_{10}\rho$",
)


def _read_snapshot(path: Path, retries: int = 30) -> tuple[int, np.ndarray]:
    """Read a complete HDF5 state while another process appends samples."""

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with h5py.File(path, "r", swmr=True) as handle:
                group = handle["mcmc"]
                iteration = int(group.attrs["iteration"])
                if iteration < 1:
                    raise ValueError("backend has no stored samples")
                chain = np.asarray(group["chain"][:iteration], dtype=float)
                if chain.shape[0] != iteration:
                    raise ValueError(
                        f"iteration {iteration} does not match chain length "
                        f"{chain.shape[0]}"
                    )
            return iteration, chain
        except (OSError, KeyError, ValueError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(0.2)
    raise RuntimeError(f"could not read a consistent snapshot: {last_error}")


def _load_chain(chain_dir: Path, burn: int) -> tuple[int, np.ndarray, dict]:
    config_path = chain_dir / "run_config.json"
    chain_path = chain_dir / "chain.h5"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    iteration, chain_z = _read_snapshot(chain_path)
    if not 0 <= burn < iteration:
        raise ValueError(f"burn={burn} is invalid for iteration={iteration}")
    center = np.asarray(config["center"], dtype=float)
    scales = np.asarray(config["scales"], dtype=float)
    if chain_z.shape[-1] != center.size or scales.shape != center.shape:
        raise ValueError("chain and run_config dimensions do not agree")
    chain_phi = center[None, None, :] + scales[None, None, :] * chain_z
    plotted = np.empty_like(chain_phi)
    plotted[..., 0] = chain_phi[..., 0]
    plotted[..., 1] = np.exp(chain_phi[..., 1])
    plotted[..., 2] = chain_phi[..., 2]
    plotted[..., 3] = chain_phi[..., 3] / np.log(10.0)
    plotted[..., 4] = np.exp(chain_phi[..., 4])
    plotted[..., 5] = np.rad2deg(chain_phi[..., 5])
    plotted[..., 6] = chain_phi[..., 6] / np.log(10.0)
    return iteration, plotted, config


def _corner_samples(
    chain: np.ndarray, burn: int, maximum: int, seed: int
) -> np.ndarray:
    samples = chain[burn:].reshape(-1, chain.shape[-1])
    if len(samples) <= maximum:
        return samples
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(samples), size=maximum, replace=False))
    return samples[indices]


def _trace_chain(chain: np.ndarray, burn: int, maximum_steps: int) -> np.ndarray:
    trace = chain[burn:]
    if trace.shape[0] <= maximum_steps:
        return trace
    indices = np.linspace(0, trace.shape[0] - 1, maximum_steps, dtype=int)
    return trace[indices]


def _truth_values(event_dir: Path) -> np.ndarray:
    truth = json.loads((event_dir / "truth.json").read_text(encoding="utf-8"))
    alpha_deg = (180.0 - float(truth["alpha_deg"])) % 360.0
    if alpha_deg >= 180.0:
        alpha_deg -= 360.0
    return np.asarray(
        [
            float(truth["t0_day"]),
            float(truth["tE_days"]),
            -float(truth["u0"]),
            np.log10(float(truth["planet_q"])),
            float(truth["planet_s"]),
            alpha_deg,
            np.log10(float(truth["rho"])),
        ],
        dtype=float,
    )


def _plot_corner_overlay(
    native_samples: np.ndarray,
    vbm_samples: np.ndarray,
    truth: np.ndarray,
    path: Path,
) -> None:
    import corner

    # Use corner.corner's own defaults for both datasets.  Passing the same
    # figure is the package-supported way to overplot a second chain.
    figure = corner.corner(
        native_samples,
        labels=PLOT_LABELS,
        color="#d62728",
        truths=truth,
        truth_color="black",
    )
    corner.corner(
        vbm_samples,
        color="#1f77b4",
        fig=figure,
    )
    figure.savefig(path, dpi=160)
    import matplotlib.pyplot as plt

    plt.close(figure)


def _plot_trace_overlay(
    native_trace: np.ndarray,
    vbm_trace: np.ndarray,
    truth: np.ndarray,
    path: Path,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        native_trace.shape[-1],
        1,
        sharex=True,
        figsize=(16, 18),
    )
    for index, axis in enumerate(np.atleast_1d(axes)):
        axis.plot(native_trace[:, :, index], color="#d62728", alpha=0.18)
        axis.plot(vbm_trace[:, :, index], color="#1f77b4", alpha=0.18)
        axis.axhline(truth[index], color="black", linestyle="--", linewidth=1.0)
        axis.set_ylabel(PLOT_LABELS[index])
    axes[-1].set_xlabel("step")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, default=NATIVE_DIR_DEFAULT)
    parser.add_argument("--vbm-dir", type=Path, default=VBM_DIR_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--burn", type=int, default=128)
    parser.add_argument("--max-corner-samples", type=int, default=20000)
    parser.add_argument("--max-trace-steps", type=int, default=6000)
    args = parser.parse_args()
    if args.burn < 0 or args.max_corner_samples < 1 or args.max_trace_steps < 1:
        parser.error("burn must be non-negative and sample limits must be positive")

    # corner imports ArviZ, which writes its once-per-day warning stamp. Keep
    # that cache and Matplotlib's cache in writable temporary directories.
    cache_root = Path("/tmp/lcbinint-plot-cache")
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")

    native_dir = args.native_dir.resolve()
    vbm_dir = args.vbm_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    native_iteration, native_chain, native_config = _load_chain(
        native_dir, args.burn
    )
    vbm_iteration, vbm_chain, vbm_config = _load_chain(vbm_dir, args.burn)
    truth = _truth_values(EVENT_DIR)
    native_samples = _corner_samples(
        native_chain, args.burn, args.max_corner_samples, 9910005
    )
    vbm_samples = _corner_samples(
        vbm_chain, args.burn, args.max_corner_samples, 9910006
    )
    _plot_corner_overlay(
        native_samples,
        vbm_samples,
        truth,
        output_dir / "corner_overlay.png",
    )
    _plot_trace_overlay(
        _trace_chain(native_chain, args.burn, args.max_trace_steps),
        _trace_chain(vbm_chain, args.burn, args.max_trace_steps),
        truth,
        output_dir / "trace_overlay.png",
    )
    records = {
        "native": {
            "chain_dir": str(native_dir),
            "iteration": native_iteration,
            "burn": args.burn,
            "walkers": int(native_chain.shape[1]),
            "corner_samples": int(len(native_samples)),
            "trace_steps": int(min(args.max_trace_steps, native_iteration - args.burn)),
            "engine": native_config.get("engine", "lcbinint"),
        },
        "VBM": {
            "chain_dir": str(vbm_dir),
            "iteration": vbm_iteration,
            "burn": args.burn,
            "walkers": int(vbm_chain.shape[1]),
            "corner_samples": int(len(vbm_samples)),
            "trace_steps": int(min(args.max_trace_steps, vbm_iteration - args.burn)),
            "engine": vbm_config.get("engine", "VBMicrolensing"),
        },
        "truth": truth.tolist(),
        "colors": {"native": "#d62728", "VBM": "#1f77b4", "truth": "black"},
        "corner_png": str((output_dir / "corner_overlay.png").resolve()),
        "trace_png": str((output_dir / "trace_overlay.png").resolve()),
    }

    (output_dir / "snapshot.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for label in ("native", "VBM"):
        print(
            f"{label}: iteration={records[label]['iteration']}; "
            f"corner={output_dir / 'corner_overlay.png'}; "
            f"trace={output_dir / 'trace_overlay.png'}"
        )


if __name__ == "__main__":
    main()
