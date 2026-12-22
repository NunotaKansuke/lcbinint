"""Audit prebuilt native packages against archived binary caustic cases."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("archive", type=Path, help="directory containing the caustic inputs and reference corrections")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--save", type=Path, help="store per-case results as npz")
    args = parser.parse_args()
    root = args.build.resolve()
    # An editable installation can redirect imports before sys.path is read.
    sys.meta_path[:] = [finder for finder in sys.meta_path
                        if type(finder).__module__ != "_lcbinint_editable"]
    sys.path.insert(0, str(root))
    import lcbinint as lc

    native = Path(lc._native.__file__).resolve()
    if not all(path.is_relative_to(root) for path in (native, Path(lc.__file__).resolve())):
        raise RuntimeError(f"unexpected import {lc.__file__}, {native}")
    inputs = args.archive / "adaptive-vbm-six-panel-20261014/inputs.tsv"
    fixes = args.archive / "polar-relative-matched-six-panel-20261015/reference-adjudications.tsv"
    reference = {r["geom_id"]: float(r["adjudicated_reference"]) for r in rows(fixes)}
    report = dict(native=digest(native), inputs=digest(inputs), fixes=digest(fixes), rtol=args.rtol)
    cases = {}
    for row in rows(inputs):
        s, q, rho, y, t, c = (float(row[k]) for k in ("s", "q", "rho", "y", "time", "c"))
        params = dict(s=s, q=q, rho=rho, u0=-y, t0=0., tE=1., alpha=0.)
        ref = reference.get(row["geom_id"], float(row["reference"]))
        cases.setdefault(c, []).append((np.array([t]), params, ref, int(row["geom_id"])))
    arrays = {}
    for c, group in sorted(cases.items()):
        model = lc.LightCurve(lens="binary", ld_c=c, options=lc.Options(
            coordinates="vbm", binary_integration_chart="angular",
            finite_source_tol=1e-12, finite_source_reltol=args.rtol))
        ref = np.array([r for _, _, r, _ in group])
        arrays[f"{c}_ids"] = [i for _, _, _, i in group]
        arrays[f"{c}_reference"] = ref
        for gradient in (False, True):
            label = f"{c}_{'gradient' if gradient else 'value'}"
            for times, params, _, _ in group[:32]:
                model(times, params, with_gradient=gradient)
            cpu = process_time_ns()
            start = perf_counter_ns()
            results = [model(times, params, with_gradient=gradient)
                       for times, params, _, _ in group]
            wall = perf_counter_ns() - start
            cpu = process_time_ns() - cpu
            mu = np.concatenate([a.magnifications for a in results])
            ok = np.concatenate([a.value_converged for a in results])
            error = np.abs(mu / ref - 1)
            arrays[label] = mu
            arrays[label + "_converged"] = ok
            summary = dict(count=len(group), cpu_ms=cpu / 1e6, wall_ms=wall / 1e6,
                           converged=int(ok.sum()), max_relative=float(error.max()),
                           above_target=int((ok & (error > args.rtol)).sum()))
            if gradient:
                jac = np.concatenate([a.gradients for a in results])
                valid = np.concatenate([a.gradient_valid for a in results])
                arrays[label + "_jac"] = jac
                arrays[label + "_valid"] = valid
                summary.update(valid=int(valid.sum()), finite=bool(np.isfinite(jac).all()))
            else:
                scalar = mu
            report[label] = summary
            del results
        report[f"{c}_max_path_difference"] = float(np.max(np.abs(scalar / mu - 1)))
    if args.save:
        np.savez(args.save, **arrays)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
