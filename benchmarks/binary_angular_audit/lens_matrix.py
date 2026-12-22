"""Time public light curves on a single CPU and check the full native outputs."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import thread_time_ns

import numpy as np

from curves import cases, epochs, load, vbm_params

EVIDENCE = Path(__file__).resolve().parents[2] / "evidence"
TRIPLE = EVIDENCE / "triple_final_vbm_speed_20261029"
METHODS = ("Singlepoly", "Multipoly", "Nopoly")


def inputs(group):
    if group == "binary":
        for row in cases():
            yield row["id"], row["params"], epochs(row), row["limb"], row["tol"], row["tol"]
    else:
        for path in sorted((TRIPLE / "inputs").glob("*.json")):
            r = json.loads(path.read_text())
            yield path.stem, r["params"], r["epochs"], r["limb"], 0., r["rtol"]


def model(lib, group, limb, atol, rtol):
    extra = {"binary_integration_chart": "angular"} if group == "binary" else {}
    options = lib.Options(coordinates="vbm", finite_source_tol=atol,
                          finite_source_reltol=rtol, **extra)
    return lib.LightCurve(lens=group, ld_c=limb, options=options)


def native(lib, group, reps, dest):
    data = {}
    for name, p, times, limb, atol, rtol in inputs(group):
        curve = model(lib, group, limb, atol, rtol)
        samples = [[], []]
        for i in range(reps + 2):
            for grad in ((0, 1) if i % 2 == 0 else (1, 0)):
                start = thread_time_ns()
                out = curve(times, p, with_gradient=bool(grad))
                elapsed = thread_time_ns() - start
                if i < 2:
                    del out
                    continue
                samples[grad].append(elapsed / 1e6)
                if not out.value_converged.all() or not np.isfinite(out.magnifications).all():
                    raise RuntimeError(name)
                fields = ["magnifications", "status", "value_converged",
                          "support_required", "support_certified"]
                if grad:
                    fields.extend(["gradient_valid", "gradients"])
                for key in fields:
                    item = f"{name}/{grad}/{key}"
                    array = np.asarray(getattr(out, key))
                    if i == 2:
                        data[item] = array.copy()
                    elif not np.allclose(array, data[item], rtol=1e-12, atol=1e-12):
                        raise RuntimeError(f"non-repeatable {item}")
                del out
        data[name + "/ms"] = samples
    np.savez(dest, **data)


def vbm(lib, row, method, reps):
    name, p, times, limb, atol, rtol = row
    solver = lib.VBMicrolensing()
    vp = vbm_params(p)
    if method == "binary":
        evaluate = solver.BinaryLightCurve
        times = times.tolist()
    else:
        solver.SetMethod(getattr(solver.Method, method))
        vp = [math.log(p[k]) if k in ("s", "q", "rho", "tE", "sep2", "q2") else p[k]
              for k in ("s", "q", "u0", "alpha", "rho", "tE", "t0", "sep2", "q2", "ang")]
        evaluate = solver.TripleLightCurve
    solver.Tol, solver.RelTol, solver.a1, solver.a2 = atol, rtol, limb, 0.
    solver.SetLDprofile(solver.LDlinear)
    samples, values = [], []
    for i in range(reps + 2):
        start = thread_time_ns()
        out = evaluate(vp, times)
        elapsed = thread_time_ns() - start
        if i >= 2:
            samples.append(elapsed / 1e6)
            mu = np.asarray(out[0])
            if mu.shape != (len(times),) or not np.all(np.isfinite(mu) & (mu > 0)):
                return {"error": "invalid"}
            values.append(mu.tolist())
        del out
    return {"ms": samples, "mu": values}


def compare_vbm(dest, reps):
    lib = load(None)
    with dest.open("w") as stream:
        for group in ("binary", "triple"):
            for row in inputs(group):
                for method in (("binary",) if group == "binary" else METHODS):
                    if group == "binary":
                        result = vbm(lib, row, method, reps)
                    else:
                        # Some solvers abort or stall. A failed run stays in the denominator.
                        cmd = [sys.executable, __file__, "worker", row[0], method, "--reps", str(reps)]
                        proc = subprocess.run(cmd, capture_output=True)
                        result = (json.loads(proc.stdout) if proc.returncode == 0
                                  else {"error": f"exit {proc.returncode}"})
                    print(json.dumps(dict(case=row[0], method=method, **result)), file=stream, flush=True)


def stress(lib, source, dest):
    rows = json.loads(source.read_text())
    with dest.open("w") as stream:
        for i, r in enumerate(rows):
            curve = model(lib, "triple", r["limb"], 0., r["rtol"])
            for grad in (False, True):
                out = curve(r["epochs"], r["params"], with_gradient=grad)
                fields = ["magnifications", "status", "value_converged",
                          "support_required", "support_certified"]
                if grad:
                    fields.extend(["gradient_valid", "gradients"])
                result = {k: getattr(out, k).tolist() for k in fields}
                print(json.dumps([i, grad, result]), file=stream)


def combine(dest, *sources):
    """Pool timings across runs after checking every returned array."""
    for group in ("binary", "triple"):
        runs = []
        for source in sources:
            with np.load(f"{source}.{group}.npz") as f:
                runs.append(dict(f))
        data = runs[0].copy()
        for k in data:
            if k.endswith("/ms"):
                data[k] = np.concatenate([run[k] for run in runs], axis=1)
            elif not all(np.array_equal(run[k], data[k]) for run in runs[1:]):
                raise RuntimeError(f"non-repeatable {k}")
        np.savez(f"{dest}.{group}.npz", **data)


def check_results(old, new, compare_gradients):
    """Keep exact equality as the default for the original timing matrix."""
    if set(old.files) != set(new.files):
        raise RuntimeError("different native result sets")
    changes = {}
    for key in old.files:
        if key.endswith("/ms"):
            continue
        a, b = old[key], new[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise RuntimeError(f"native layout change in {key}")
        if np.array_equal(a, b):
            continue
        if compare_gradients and "/1/" in key:
            field = key.split("/")[-1]
            if field == "gradient_valid" and not np.any(a & ~b):
                changes["new_valid"] = changes.get("new_valid", 0) + int((b & ~a).sum())
                continue
            # Regression limits against the baseline, independent of the
            # user's requested tolerance and the solver's own validity checks.
            if field in ("magnifications", "gradients"):
                delta = float(np.max(np.abs(b - a) / np.maximum(1., np.abs(a))))
                if delta <= (1e-8 if field == "magnifications" else 1e-6):
                    changes[field] = max(changes.get(field, 0.), delta)
                    continue
        raise RuntimeError(f"native change in {key}")
    return changes


def report(before, after, path, *, compare_gradients=False):
    methods = {(r["case"], r["method"]): r for r in map(json.loads, Path(path).read_text().splitlines())}
    references = {}
    for r in json.loads((TRIPLE / "references.json").read_text()):
        references.setdefault((r["case"], r["index"]), set()).update(r["references"])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["lens", "case", "epochs", "valid_gradients", "rtol",
                     "old_ms", "old_grad_ms", "value_ms", "grad_ms", "overhead_pct",
                     "method", "vbm_ms", "comparison", "vbm_over_value", "vbm_over_grad"])
    for group in ("binary", "triple"):
        with np.load(f"{before}.{group}.npz") as old, np.load(f"{after}.{group}.npz") as new:
            changes = check_results(old, new, compare_gradients)
            if compare_gradients:
                print(group, changes, file=sys.stderr)
            for name, _, t, _, _, rtol in inputs(group):
                v, g = np.median(new[name + "/ms"], axis=1)
                valid = new[name + "/1/gradient_valid"].sum()
                row = [group, name, len(t), valid, rtol, *np.median(old[name + "/ms"], axis=1),
                       v, g, round(100 * (g / v - 1), 2)]
                mu = [new[f"{name}/{i}/magnifications"] for i in (0, 1)]
                for method in (("binary",) if group == "binary" else METHODS):
                    r = methods[name, method]
                    if "error" in r:
                        writer.writerow(row + [method, "", r["error"], "", ""])
                        continue
                    ms = np.median(r["ms"])
                    if group == "binary":
                        # Pairwise agreement only. Neither solver is ground truth.
                        err = max(np.max(np.abs(r["mu"] / m - 1)) for m in mu)
                        status = "agree" if err <= rtol else "disagree"
                    else:
                        ref = [references.get((int(name), j)) for j in range(len(t))]
                        status = "partial"
                        if all(ref):
                            err = max(abs(a[j] / x - 1) for j, vals in enumerate(ref)
                                      for x in vals for a in mu + r["mu"])
                            status = "pass" if err <= rtol else "miss"
                    writer.writerow(row + [method, ms, status, round(ms / v, 4), round(ms / g, 4)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["worker", "native", "vbm", "stress", "combine", "report"])
    parser.add_argument("args", nargs="+")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--compare-gradients", action="store_true",
                        help="report bounded changes in gradient calls, rejecting lost validity")
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1 or args.reps < 1:
        parser.error("pin to one CPU and use positive repetitions")
    if args.action == "worker":
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CPU, (10, 11))
        import VBMicrolensing
        name, method = args.args
        row = next(r for r in inputs("triple") if r[0] == name)
        print(json.dumps(vbm(VBMicrolensing, row, method, args.reps)))
    elif args.action == "vbm":
        compare_vbm(Path(args.args[0]), args.reps)
    elif args.action == "native":
        build, dest = args.args
        lib = load(Path(build))
        for group in ("binary", "triple"):
            native(lib, group, args.reps, f"{dest}.{group}.npz")
    elif args.action == "stress":
        build, source, dest = args.args
        stress(load(Path(build)), Path(source), Path(dest))
    elif args.action == "combine":
        combine(*args.args)
    else:
        report(*args.args, compare_gradients=args.compare_gradients)


if __name__ == "__main__":
    main()
