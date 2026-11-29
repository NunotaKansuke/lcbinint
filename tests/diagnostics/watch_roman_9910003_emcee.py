#!/usr/bin/env python3
"""Show live progress for the Roman 9910003 emcee HDF backend."""

from __future__ import annotations

import argparse
import site
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVENT_DIR = ROOT / "data/events/roman-9910003"
DEFAULT_CHAIN_DIR = EVENT_DIR / "emcee_fixed_errors"

for _site_path in [*site.getsitepackages(), site.getusersitepackages()]:
    if _site_path and _site_path not in sys.path:
        sys.path.append(_site_path)

import emcee


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _read_iteration(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        backend = emcee.backends.HDFBackend(str(path), read_only=True)
        return int(backend.iteration)
    except (OSError, RuntimeError, ValueError):
        # HDF5 can be locked briefly while the sampler appends a step.
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain-dir", type=Path, default=DEFAULT_CHAIN_DIR)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument(
        "--stale-after",
        type=float,
        default=120.0,
        help="flag the last saved iteration when no new step arrives for this long",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.interval <= 0.0 or args.stale_after <= 0.0:
        parser.error("--steps, --interval, and --stale-after must be positive")

    chain_dir = args.chain_dir.resolve()
    backend_path = chain_dir / "chain.h5"
    started = time.monotonic()
    rate_window_started = started
    rate_window_step: int | None = None
    last_iteration: int | None = None
    last_update = started
    rate = 0.0
    width = 36

    try:
        while True:
            iteration = _read_iteration(backend_path)
            elapsed = time.monotonic() - started
            if iteration is None:
                completed = 0
                state = "waiting for readable checkpoint"
            else:
                completed = min(iteration, args.steps)
                now = time.monotonic()
                if last_iteration is None or iteration != last_iteration:
                    last_iteration = iteration
                    last_update = now
                if rate_window_step is None:
                    rate_window_step = iteration
                    rate_window_started = now
                elif now - rate_window_started >= 10.0:
                    elapsed_window = now - rate_window_started
                    if iteration > rate_window_step:
                        rate = (iteration - rate_window_step) / elapsed_window
                    else:
                        rate = 0.0
                    rate_window_step = iteration
                    rate_window_started = now
                if iteration >= args.steps:
                    figures = (
                        chain_dir / "corner.png",
                        chain_dir / "trace.png",
                        chain_dir / "lightcurve.png",
                    )
                    if all(path.is_file() for path in figures):
                        state = "complete; figures ready"
                    else:
                        state = "sampling complete; saving summary/figures"
                else:
                    idle = now - last_update
                    if idle >= args.stale_after:
                        state = (
                            f"no saved step for {_format_duration(idle)}; "
                            "slow or stalled ensemble update"
                        )
                    else:
                        state = "sampling"

            fraction = completed / args.steps
            filled = min(width, int(width * fraction))
            bar = "█" * filled + "░" * (width - filled)
            percent = 100.0 * fraction
            eta = (
                "--:--"
                if rate <= 0.0 or completed >= args.steps
                else _format_duration((args.steps - completed) / rate)
            )
            current_text = "--" if iteration is None else str(iteration)
            line = (
                f"\r[{bar}] {current_text}/{args.steps} ({percent:5.1f}%) "
                f"{state}; ETA {eta}; elapsed {_format_duration(elapsed)}"
            )
            print(line, end="", flush=True)
            if (
                iteration is not None
                and iteration >= args.steps
                and state == "complete; figures ready"
            ):
                print()
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nprogress watcher stopped; sampler is unaffected")


if __name__ == "__main__":
    main()
