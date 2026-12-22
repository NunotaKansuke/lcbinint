"""Compare native packages and VBMicrolensing on the same binary trajectories."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np


# Name, separation, mass ratio, source radius, impact parameter, angle (rad),
# tau interval and epoch count. These are stress cases, not population weights.
EXTRA = [
    ("small_disk", 1.1, .01, 1e-5, .4, .3, -1., 1., 401),
    ("wide_wing", 2.5, .001, .001, .35, -.7, -2., 2., 401),
    ("close_wing", .35, .05, .002, .6, 2., -1., 1., 401),
    ("equal_wing", 1., 1., .001, 1.1, .2, -1., 1., 401),
    ("low_q", 1.25, 1e-6, 1e-4, .08, -.8, -.4, .4, 401),
    ("mass_swap", .9, 10., 2e-4, .4, .9, -.3, .3, 161),
    ("close_peak", .45, .001, .0003, .001, .1, -.01, .01, 161),
    ("wide_peak", 1.8, .003, .0005, .003, -.2, -.02, .02, 161),
    ("planet_peak", 1.02, 1e-5, .0001, .0003, .9, -.006, .006, 161),
    ("axis", .8, .3, .002, 0., 0., -.3, .3, 161),
    ("equal_close", .5, 1., .005, .005, .9, -.15, .15, 161),
    ("equal_wide", 2.1, 1., .005, .03, -.5, -.3, .3, 161),
    ("sparse", 1.3, .02, .001, .06, -.3, -1., 1., 31),
    ("shuffled", 1.3, .02, .001, .06, -.3, -1., 1., 31),
]


def cases():
    archive = Path(__file__).resolve().parents[2] / "evidence/holonomic/lightcurve_matrix_20261015"
    for row in json.loads((archive / "cases.json").read_text()):
        if row["limb"] in (0., .5) and row["tol"] == 1e-4:
            yield row
    for i, (name, s, q, rho, u0, angle, lo, hi, n) in enumerate(EXTRA):
        p = dict(s=s, q=q, rho=rho, u0=u0, alpha=angle, tE=10., t0=0.)
        for tol in ((1e-3, 1e-4, 1e-5) if i < 5 else (1e-3, 1e-4)):
            for c in (0., .5, .9):
                yield dict(case=name, params=p, limb=c, tol=tol, n_times=n,
                           tau_min=lo, tau_max=hi, id=f"{name}_ld{c}_tol{tol}")


def load(build):
    if build is None:
        import VBMicrolensing as vbm
        from importlib.metadata import version
        print("VBMicrolensing", version("VBMicrolensing"), file=sys.stderr)
        return vbm
    root = build.resolve()
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != "_lcbinint_editable"]
    sys.path.insert(0, str(root))
    import lcbinint as lc
    native = Path(lc._native.__file__).resolve()
    if not all(p.is_relative_to(root) for p in (native, Path(lc.__file__).resolve())):
        raise RuntimeError("unexpected native build")
    print(native, hashlib.sha256(native.read_bytes()).hexdigest(), file=sys.stderr)
    return lc


def epochs(case):
    p = case["params"]
    t = p["t0"] + p["tE"] * np.linspace(case["tau_min"], case["tau_max"], case["n_times"])
    if case["case"] == "shuffled":
        np.random.default_rng(173).shuffle(t)
    return t


def vbm_params(p):
    return [np.log(p["s"]), np.log(p["q"]), p["u0"], p["alpha"],
            np.log(p["rho"]), np.log(p["tE"]), p["t0"]]


def measure(lib, native, case, reps, time_gradient=False):
    p, c, tol = case["params"], case["limb"], case["tol"]
    t = epochs(case)
    if native:
        model = lib.LightCurve(lens="binary", ld_c=c, options=lib.Options(
            coordinates="vbm", binary_integration_chart="angular",
            finite_source_tol=tol, finite_source_reltol=tol))
        evaluate = (lambda: model(t, p, with_gradient=True)) if time_gradient else (lambda: model(t, p))
    else:
        model = lib.VBMicrolensing()
        model.a1, model.a2, model.Tol, model.RelTol = c, 0., tol, tol
        ts = t.tolist()
        vp = vbm_params(p)
        evaluate = lambda: model.BinaryLightCurve(vp, ts)
    times = []
    for i in range(reps + 1):
        start = perf_counter_ns()
        result = evaluate()
        elapsed = perf_counter_ns() - start
        if i:
            times.append(elapsed / 1e6)
        if i < reps:
            del result
    if time_gradient:
        gradient = result
        result = model(t, p)
    mu = np.asarray(result.magnifications if native else result[0])
    if mu.shape != t.shape or not np.all(np.isfinite(mu) & (mu > 0)):
        raise ValueError("invalid magnification")
    arrays = {"mu": mu, "grad_ms" if time_gradient else "ms": times}
    if native:
        if not time_gradient:
            gradient = model(t, p, with_gradient=True)
        arrays.update(ok=result.value_converged, status=result.status,
                      support=result.support_required, certified=result.support_certified,
                      grad_mu=gradient.magnifications, grad_ok=gradient.value_converged,
                      grad_status=gradient.status, grad_support=gradient.support_required,
                      grad_certified=gradient.support_certified,
                      jac=gradient.gradients, valid=gradient.gradient_valid)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", type=Path)
    group.add_argument("--vbm", action="store_true")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--gradient", action="store_true",
                        help="time the native value and Jacobian call together")
    args = parser.parse_args()
    if args.gradient and args.vbm:
        parser.error("--gradient requires --build")
    if args.reps < 1 or len(os.sched_getaffinity(0)) != 1:
        parser.error("use a single CPU and a positive repeat count")
    lib = load(args.build)
    data = {}
    for case in cases():
        try:
            result = measure(lib, not args.vbm, case, args.reps, args.gradient)
        except Exception as error:
            print(case["id"], error, file=sys.stderr, flush=True)
            result = dict(error=str(error))
        for key, values in result.items():
            data[case["id"] + "/" + key] = values
    np.savez(args.out, **data)


if __name__ == "__main__":
    main()
