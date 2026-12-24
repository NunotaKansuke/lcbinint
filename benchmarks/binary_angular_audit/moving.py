"""Time public orbital light curves and compare with a tighter same-build run."""
import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from curves import load


# Case, separation, mass ratio, radius, impact parameter, g1, epoch count.
CASES = [
    ("sparse", 1., .001, .003, .03, .2, 101),
    ("close", .8, .01, .001, .07, .02, 501),
    ("wide", 1.3, .1, .005, .04, .01, 501),
    ("planet", .95, .0001, .001, .01, .03, 1001),
    ("dense", 1., .001, .003, .03, .2, 1001),
]


def measure(lc, orbit, case, repeats):
    name, s, q, rho, u0, rate, count = case
    times = np.linspace(-.35, .65, count)
    p = dict(t0=0., u0=u0, tE=1., alpha=-.08, rho=rho, q=q, s=s,
             g1=rate, g2=.03, g3=.04)
    if orbit == "kepler":
        p.update(lom_szs=.7, lom_ar=1.3)

    def curve(tol):
        options = lc.Options(coordinates="vbm", tol=tol, reltol=tol)
        return lc.LightCurve(orbital_motion=orbit, t_ref=.1, ld_c=.5, options=options)

    model = curve(1.e-3)

    def run(gradient):
        result = model(times, p, with_gradient=gradient, with_diagnostics=True)
        elapsed = []
        for _ in range(repeats):
            start = perf_counter_ns()
            result = model(times, p, with_gradient=gradient, with_diagnostics=True)
            elapsed.append(perf_counter_ns() - start)
        return result, np.median(elapsed) / 1.e6

    ordinary, value_ms = run(False)
    fused, gradient_ms = run(True)
    ref = curve(1.e-7)(times, p, with_gradient=True, with_diagnostics=True)
    for result in (ordinary, fused, ref):
        if not np.all(result.value_converged):
            raise RuntimeError(f"{orbit}/{name} has unconverged magnifications")
        if not np.all(result.support_certified[result.support_required]):
            raise RuntimeError(f"{orbit}/{name} lacks required image support")
    dv = max(np.max(abs(r.magnifications / ref.magnifications - 1.))
             for r in (ordinary, fused))
    dg = abs(fused.gradients - ref.gradients) / np.maximum(1., abs(ref.gradients))
    valid = fused.gradient_valid
    return dict(orbit=orbit, case=name, epochs=count, value_ms=value_ms,
                value_gradient_ms=gradient_ms, support_required=fused.support_required.sum(),
                gradient_valid=valid.sum(), reference_gradient_valid=ref.gradient_valid.sum(),
                max_rel_value_delta=dv, max_scaled_gradient_delta=np.max(dg[valid]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    lc = load(args.build)
    writer = None
    for orbit in ("circular", "kepler"):
        for case in CASES:
            row = measure(lc, orbit, case, args.repeats)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
