"""Time public source-orbit derivatives and check them against scalar differences."""
import argparse
from pathlib import Path
import runpy
from time import perf_counter_ns

import numpy as np

from curves import load


def differences(model, t, params, result):
    stable = checked = 0
    worst = 0.
    for j, name in enumerate(result.gradient_parameters):
        key = "inc_xa" if name == "w2" and "inc_xa" in params else name
        step = 1.e-5 if key == "t0" else 1.e-6 * max(1., abs(params[key]))
        estimates = []
        for h in (step, step/2, step/4):
            a, b = [model(t, {**params, key: params[key]+sign*h}) for sign in (1, -1)]
            if not np.all(a.value_converged & b.value_converged):
                raise ArithmeticError(f"Unconverged difference for {name}")
            estimates.append((a.magnifications-b.magnifications)/(2*h))
        ref = (4*estimates[2]-estimates[1])/3
        coarse = (4*estimates[1]-estimates[0])/3
        scale = np.maximum(1., abs(ref))
        use = abs(ref-coarse) < 1.e-5 * scale
        stable += use.sum()
        use &= result.gradient_valid
        checked += use.sum()
        error = abs(result.gradients[:, j]-ref)/scale
        if not np.isfinite(error[use]).all():
            raise ArithmeticError(f"Nonfinite derivative for {name}")
        worst = max(worst, error[use].max(initial=0.))
    return stable, checked, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.repeats) < 1:
        parser.error("rounds and repeats must be positive")
    load(args.build)
    root = Path(__file__).resolve().parents[2]
    cases = runpy.run_path(str(root / "tests/regression/test_algebraic_boundary_xallarap.py"))
    t = 7500. + np.linspace(-7., 7., 101)
    curves = []
    for mode, extra in cases["MODES"]:
        for orbit in ("static", "circular", "kepler"):
            params, kw = cases["configuration"](mode, extra, orbit)
            model = cases["curve"](kw)
            for gradient in (False, True):
                result = model(t, params, with_gradient=gradient, with_diagnostics=True)
                if not (result.value_converged.all() and result.support_certified[result.support_required].all()):
                    raise ArithmeticError(f"Unresolved value or support for {mode} {orbit}")
            curves.append((mode, orbit, model, params, kw, result))

    totals = []
    for i in range(args.rounds):
        times = np.zeros((2, len(curves)))
        for j, (_, _, model, params, _, _) in enumerate(curves):
            for gradient in ((True, False) if i % 2 else (False, True)):
                model(t, params, with_gradient=gradient, with_diagnostics=True)
                samples = []
                for _ in range(args.repeats):
                    start = perf_counter_ns()
                    result = model(t, params, with_gradient=gradient, with_diagnostics=True)
                    samples.append(perf_counter_ns()-start)
                times[int(gradient), j] = np.median(samples) * 1.e-6
        totals.append(times.copy())
        print("round", i+1, "value_ms, gradient_ms", *times.sum(axis=1), flush=True)
    totals = np.asarray(totals)
    for lens in ("static", "circular", "kepler"):
        selected = [orbit == lens for _, orbit, *_ in curves]
        value, gradient = np.median(totals[:, :, selected].sum(axis=2), axis=0)
        print(lens, "median_ms", value, gradient, "overhead", gradient/value-1)
    value, gradient = np.median(totals.sum(axis=2), axis=0)
    print("median_ms", value, gradient, "overhead", gradient/value-1)
    if not args.timing_only:
        failed = False
        for mode, orbit, _, params, kw, result in curves:
            stable, checked, worst = differences(cases["curve"](kw, 1.e-8), t, params, result)
            print(mode, orbit, "components", result.gradients.size, "stable", stable,
                  "checked", checked, "max_scaled_error", worst, flush=True)
            failed |= checked != result.gradients.size or worst > 1.e-4
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
