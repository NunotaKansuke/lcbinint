"""Time two native builds on one core, alternating the order within each case."""
import argparse
import csv
import hashlib
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

from curves import cases, load, measure


def worker(conn, build, reps):
    # Each extension needs its own interpreter. Only one worker runs at a time.
    lib = load(build)
    with conn:
        conn.send("ready")
        while (job := conn.recv()) is not None:
            case, gradient = job
            arrays = measure(lib, True, case, reps, gradient)
            ms = arrays.pop("grad_ms" if gradient else "ms")
            fingerprints = {}
            for key, value in arrays.items():
                a = np.asarray(value)
                fingerprints[key] = (a.dtype.str, a.shape, hashlib.sha256(a.tobytes()).digest())
            conn.send((ms, fingerprints))


def compare(a, b, rounds):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "epochs", "mode", "base_ms", "candidate_ms", "speedup"])
    for case in cases():
        for gradient in (False, True):
            samples = {a: [], b: []}
            for r in range(rounds):
                expected = None
                for conn in ((a, b) if r % 2 == 0 else (b, a)):
                    conn.send((case, gradient))
                    ms, actual = conn.recv()
                    if expected is None:
                        expected = actual
                    if actual != expected:
                        changed = [k for k in expected if expected[k] != actual.get(k)]
                        raise ValueError(f"{case['id']} {gradient=} {r=} changed {changed}")
                    samples[conn].extend(ms)
            old, new = (np.median(samples[c]) for c in (a, b))
            writer.writerow([case["id"], case["n_times"], "gradient" if gradient else "value",
                             f"{old:.7f}", f"{new:.7f}", f"{old/new:.6f}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1 or args.reps < 1 or args.rounds < 2 or args.rounds % 2:
        parser.error("pin one CPU, choose positive reps and an even, positive number of rounds")
    ctx = mp.get_context("spawn")
    workers = []
    try:
        for build in (args.baseline, args.candidate):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, build, args.reps))
            proc.start()
            child.close()
            workers.append((parent, proc))
            if parent.recv() != "ready":
                raise RuntimeError("worker failed to load")
        compare(workers[0][0], workers[1][0], args.rounds)
    finally:
        for conn, proc in workers:
            try:
                conn.send(None)
            except BrokenPipeError:
                pass
            conn.close()
            proc.join()


if __name__ == "__main__":
    main()
