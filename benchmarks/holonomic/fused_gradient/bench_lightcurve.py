"""Single-thread, four-case public API benchmark. Run with the desired build on PYTHONPATH."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


EVENTS = (
    (0.95, 0.01, 0.005, 0.012),
    (1.20, 0.01, 0.003, 0.025),
    (0.68, 0.12, 0.010, 0.050),
    (1.55, 0.06, 0.009, 0.200),
)
NAMES = ("t0", "u0", "tE", "alpha", "rho", "q", "s")


def vbm_evaluator(epochs):
    import VBMicrolensing

    engine = VBMicrolensing.VBMicrolensing()
    engine.Tol, engine.RelTol = 1e-8, 1e-4
    times = epochs.tolist()

    def value(params):
        t0, u0, tE, alpha, rho, q, sep = params
        args = [np.log(sep), np.log(q), u0, alpha, np.log(rho), np.log(tE), t0]
        return np.asarray(engine.BinaryLightCurve(args, times)[0])

    def evaluate(params, limb, gradient):
        engine.a1 = limb
        mu = value(params)
        if not gradient:
            return mu
        steps = (1e-6, 1e-6, 1e-5, 1e-5, 1e-4*params[4], 1e-4*params[5], 1e-5*params[6])
        columns = []
        for index, step in enumerate(steps):
            plus, minus = params.copy(), params.copy()
            plus[index] += step
            minus[index] -= step
            columns.append((value(plus) - value(minus)) / (2*step))
        return mu, np.column_stack(columns)

    return evaluate, {"VBMicrolensing": str(Path(VBMicrolensing.__file__).resolve())}


def lcbinint_evaluator(epochs):
    import lcbinint
    import _lcbinint_holonomic_fused as fused

    curve = lcbinint.LightCurve(lens="binary", options=lcbinint.Options(
        coordinates="vbm", finite_source_tol=1e-8, finite_source_reltol=1e-4))

    def evaluate(params, limb, gradient):
        values = dict(zip(NAMES, params), limb_darkening_c=limb)
        if gradient:
            return curve.holonomic_gradient(epochs, values)
        return curve.info(epochs, values)

    identity = {}
    for module in (lcbinint._native, fused):
        path = Path(module.__file__).resolve()
        identity[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return evaluate, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("lcbinint", "vbm"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    epochs = np.linspace(-0.18, 0.18, 31)
    factory = lcbinint_evaluator if args.engine == "lcbinint" else vbm_evaluator
    evaluate, identity = factory(epochs)
    timings = {}
    for rep in range(args.repetitions + 1):
        for index, (sep, q, rho, u0) in enumerate(EVENTS):
            params = np.array([0., u0, 1., 0.23, rho, q, sep])
            for limb in (0., 0.5):
                for grad in (False, True):
                    start = perf_counter_ns()
                    evaluate(params, limb, grad)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    if rep:
                        timings.setdefault((index, limb, grad), []).append(elapsed)
    rows = [dict(event=i, limb=ld, gradient=g, ms=vals, median_ms=median(vals))
            for (i, ld, g), vals in timings.items()]
    args.output.write_text(json.dumps({"engine": args.engine, "identity": identity,
                                      "timings": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
