"""Join timing runs, checking each saved native result against the baseline."""
import argparse
import csv
import sys

import numpy as np

from curves import cases, epochs, vbm_params


def annulus(row, indices, order):
    """Integrate VBM uniform disks, bypassing its built-in limb rule."""
    import VBMicrolensing
    solver = VBMicrolensing.VBMicrolensing()
    solver.a1 = solver.a2 = 0.
    solver.Tol = solver.RelTol = 1e-7
    t = epochs(row)[indices].tolist()
    p = row["params"]
    params = vbm_params(p)
    outer = np.asarray(solver.BinaryLightCurve(params, t)[0])
    x, w = np.polynomial.legendre.leggauss(order)
    integral = np.zeros_like(outer)
    for f, weight in zip(1. - ((x + 1.) / 2.)**2, w / 2.):
        params[4] = np.log(p["rho"] * np.sqrt(f))
        integral += weight * f * np.asarray(solver.BinaryLightCurve(params, t)[0])
    c = row["limb"]
    return ((1. - c) * outer + c * integral) / (1. - c / 3.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--candidate", nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--vbm")
    mode.add_argument("--gradient", action="store_true")
    parser.add_argument("--annulus")
    args = parser.parse_args()
    if args.gradient and args.annulus:
        parser.error("--annulus requires --vbm")
    old, new = ([np.load(path) for path in group] for group in (args.baseline, args.candidate))
    vbm = np.load(args.vbm) if args.vbm else None
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.annulus:
        args.annulus = argparse.FileType("w")(args.annulus)
        audit = csv.writer(args.annulus, lineterminator="\n")
        audit.writerow(["id", "epoch_index", "candidate", "vbm", "annulus64", "annulus128"])
    fields = ["case", "ld", "tol", "epochs", "baseline_ms", "candidate_ms"]
    checks = ["mu", "ok", "status", "support", "certified", "grad_mu", "grad_ok", "jac", "valid"]
    if args.gradient:
        fields += ["baseline_over_candidate"]
        checks += ["grad_status", "grad_support", "grad_certified"]
    else:
        fields += ["vbm_ms", "baseline_over_candidate", "vbm_over_candidate",
                   "max_relative_difference_vbm", "above_tol_vbm"]
    writer.writerow(fields + ["invalid_gradients"])
    for row in cases():
        prefix = row["id"] + "/"
        for run in old + new + ([vbm] if args.vbm else []):
            if prefix + "error" in run:
                raise RuntimeError(prefix + str(run[prefix + "error"]))
        for key in checks:
            ref = old[0][prefix + key]
            if not np.isfinite(ref).all() or any(
                    not np.array_equal(run[prefix + key], ref) for run in old[1:] + new):
                raise ValueError(f"{prefix}{key} changed or nonfinite")
        if not old[0][prefix + "ok"].all() or not old[0][prefix + "grad_ok"].all():
            raise ValueError(prefix + "unconverged value")
        if args.gradient:
            baseline, candidate = (
                np.median([run[prefix + "grad_ms"] for run in runs]) for runs in (old, new))
            writer.writerow([row["case"], row["limb"], row["tol"], row["n_times"],
                             baseline, candidate, round(baseline / candidate, 5),
                             np.count_nonzero(~new[0][prefix + "valid"])])
            continue
        baseline, candidate, other = (
            np.median([run[prefix + "ms"] for run in runs]) for runs in (old, new, [vbm]))
        difference = np.abs(new[0][prefix + "mu"] / vbm[prefix + "mu"] - 1.)
        indices = np.flatnonzero(difference > row["tol"])
        if args.annulus and indices.size:
            coarse = annulus(row, indices, 64)
            fine = annulus(row, indices, 128)
            for i, a, b in zip(indices, coarse, fine):
                audit.writerow([row["id"], i, new[0][prefix + "mu"][i], vbm[prefix + "mu"][i], a, b])
            args.annulus.flush()
        writer.writerow([row["case"], row["limb"], row["tol"], difference.size,
                         baseline, candidate, other, round(baseline / candidate, 5),
                         round(other / candidate, 5), f"{difference.max():.7g}",
                         np.count_nonzero(difference > row["tol"]),
                         np.count_nonzero(~new[0][prefix + "valid"])])


if __name__ == "__main__":
    main()
