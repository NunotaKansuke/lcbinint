"""Audit derivatives at method switches and near binary caustic contacts.

Use a prebuilt native package. A tighter analytic run is a sensitivity check.
Only the switch audit also differentiates the value-only call numerically.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from curves import cases, epochs, load


def contacts(factors=(.95, .998, .99999, 1.00001, 1.002, 1.05)):
    # With VBM coordinates the larger mass is at +s*q/(1+q).
    # For alpha=0, t0=0, tE=1 the source is (time, u0) in this frame.
    # At phase phi the complex shear is exp(-i phi). The nonzero
    # eigenvector of the lens mapping points along exp(-i phi/2).
    for s, q, rho in [(1., .1, .005), (.5, .001, .001), (2.5, .01, .001),
                      (1., 1e-5, .0001), (1.2, .01, .003)]:
        m = 1/(1+q)
        u, v = np.poly1d([1., -2*s, s*s]), np.poly1d([1., 0., 0.])
        for phase in (0., .74):
            for z in np.roots(u*v*(-np.exp(1j*phase))+m*v+(1.-m)*u):
                w = z-s*m-m/(z-s).conjugate()-(1.-m)/z.conjugate()
                normal = 1j*np.exp(-.5j*phase)
                for sign in (1, -1):
                    for factor in factors:
                        pos = w+factor*sign*rho*normal
                        p = dict(s=s, q=q, rho=rho, u0=pos.imag, t0=0., tE=1., alpha=0.)
                        for c in (0., .5, .9):
                            yield p, np.array([pos.real]), c


def audit_tangencies(lc):
    """The critical point itself witnesses a singular limb preimage."""
    counts = Counter()
    for p, t, c in contacts((1.,)):
        model = lc.LightCurve(ld_c=c, options=lc.Options(
            coordinates="vbm", tol=1.e-4, reltol=1.e-4))
        a = model(t, p, with_gradient=True, with_diagnostics=True)
        counts["epochs"] += 1
        counts["value_failed"] += int(not a.value_converged[0])
        counts["missing_support"] += int(not a.support_certified[0])
        counts["released"] += int(a.gradient_valid[0])
    print("tangencies", json.dumps(counts, sort_keys=True), flush=True)
    if not counts["epochs"]:
        raise RuntimeError("Empty tangency sample")
    return counts["value_failed"] + counts["missing_support"] + counts["released"]


def samples(group):
    if group == "contacts":
        yield from contacts()
    elif group in ("triple", "large_source"):
        archive = Path(__file__).resolve().parents[2] / "evidence/triple_event_precision_20261029/inputs"
        files = sorted(archive.glob("*.json"))
        if group == "triple":
            files = files[::13]
        if not files:
            raise FileNotFoundError(archive)
        for path in files:
            row = json.loads(path.read_text())
            if group == "large_source" and row["params"]["rho"] != 1.:
                continue
            yield row["params"], np.array(row["epochs"]), row["limb"]
    else:
        for row in cases():
            if row["tol"] == 1.e-4 and row["limb"] <= .5:
                yield row["params"], epochs(row), row["limb"]


def differences(model, times, p, key, step):
    estimates = []
    usable = np.ones(len(times), dtype=bool)
    for h in (4*step, 2*step, step):
        plus, minus = [model(times, {**p, key: p[key]+sign*h}) for sign in (1, -1)]
        usable &= plus.value_converged & minus.value_converged
        estimates.append((plus.magnifications-minus.magnifications)/(2*h))
    a, b, c = estimates
    reference = (4*c-b)/3
    spread = abs(reference-(4*b-a)/3)/np.maximum(1., abs(reference))
    return reference, usable & (spread <= 1.e-5)


def check_switches(curve, p, times, result, counts):
    methods = np.asarray(result.finite_source_method_name)
    edges = np.flatnonzero(methods[1:] != methods[:-1])
    ix = np.unique(np.r_[edges, edges+1, result.magnifications.argmax(), 0, len(times)//2])
    valid = result.gradient_valid[ix]
    for j, key in enumerate(result.gradient_parameters):
        scale = p["tE"] if key in ("t0", "tE") else 1.
        h = 1.e-3 * min(p["rho"], p["q"] if key == "q" else 1.) * scale
        ref, stable = differences(curve, times[ix], p, key, h)
        # Small disks can make a radius-based step too small for changes
        # in orientation, timescale or separation. Decide using values alone.
        if key in ("alpha", "tE", "s"):
            for fraction in (1.e-5, 3.e-5):
                retry = valid & ~stable
                if retry.any() and h < fraction*scale:
                    ref[retry], stable[retry] = differences(
                        curve, times[ix[retry]], p, key, fraction*scale)
        counts["fd_invalid"] += int((~valid).sum())
        counts["fd_unresolved"] += int((valid & ~stable).sum())
        use = valid & stable
        error = abs(result.gradients[ix, j]-ref)/np.maximum(1., abs(ref))
        counts["fd_checked"] += int(use.sum())
        counts["fd_exceeded"] += int((use & (error > 1.e-4)).sum())
        counts["fd_max"] = max(counts["fd_max"], float(error[use].max(initial=0.)))


def audit(lc, group, reference_tol=1.e-7):
    counts = Counter()
    for p, t, c in samples(group):
        def curve(tol):
            options = lc.Options(coordinates="vbm", tol=tol, reltol=tol)
            return lc.LightCurve(lens="triple" if "q2" in p else "binary", ld_c=c, options=options)

        a = curve(1.e-4)(t, p, with_gradient=True, with_diagnostics=True)
        b = curve(reference_tol)(t, p, with_gradient=True, with_diagnostics=True)
        counts["epochs"] += len(t)
        counts["value_failed"] += int((~a.value_converged).sum())
        counts["missing_support"] += int((a.support_required & ~a.support_certified).sum())
        counts["reference_value_failed"] += int((~b.value_converged).sum())
        counts["reference_missing_support"] += int((b.support_required & ~b.support_certified).sum())
        counts["invalid"] += int((~a.gradient_valid).sum())
        counts["reference_invalid"] += int((~b.gradient_valid).sum())
        if group in ("curves", "contacts"):
            for reason, valid in zip(a.gradient_stop, a.gradient_valid):
                if not valid:
                    counts[reason] += 1
        compare = a.gradient_valid & b.gradient_valid
        if not np.isfinite(a.gradients[a.gradient_valid]).all() or not np.isfinite(b.gradients[b.gradient_valid]).all():
            raise ArithmeticError(f"Nonfinite valid gradient for {p}")
        delta = abs(a.gradients-b.gradients)/np.maximum(1., abs(b.gradients))
        counts["compared"] += int(compare.sum())
        counts["sensitive"] += int((compare & (delta.max(axis=1) > 1.e-4)).sum())
        counts["max_delta"] = max(counts["max_delta"], float(delta[compare].max(initial=0.)))
        if group == "curves":
            check_switches(curve(1.e-8), p, t, a, counts)
    if counts["epochs"] == 0:
        raise RuntimeError(f"Empty audit sample for {group}")
    print(group, reference_tol, json.dumps(counts, sort_keys=True), flush=True)
    failed = counts["value_failed"] + counts["missing_support"] + counts["fd_exceeded"] + counts["sensitive"]
    if group in ("triple", "large_source"):
        failed += (counts["reference_value_failed"] + counts["reference_missing_support"] +
                   counts["invalid"] + counts["reference_invalid"])
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    args = parser.parse_args()
    package = load(args.build)
    failures = audit_tangencies(package)
    failures += sum(audit(package, group) for group in ("curves", "contacts"))
    for group in ("triple", "large_source"):
        for tol in (1.e-5, 1.e-7):
            failures += audit(package, group, tol)
    if failures:
        raise SystemExit(f"{failures} failed checks")
