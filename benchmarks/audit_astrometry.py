"""Compare disk and angular flux, centroid and every local first derivative."""

import argparse

import numpy as np

import lcbinint as lc


def geometries(rng, triple, tracks=True):
    """Sample random lenses and three tracks, using native lens coordinates."""
    points = []
    for _ in range(225 if triple else 800):
        s = rng.uniform(.5, 2)
        q = 10**rng.uniform(-3.5, .35)
        rho = 10**rng.uniform(-3.4, -.9)
        xy = rng.standard_normal(2) * 10**rng.uniform(-2.2, .05)
        if triple:
            q2 = 10**rng.uniform(-3.5, -.3)
            b = rng.uniform(.2, 2) * np.exp(rng.uniform(-3., 3.) * 1j)
            m = 1 + q + q2
            points.append([*xy, rho, q/m, q2/m, s, b.real, b.imag])
        else:
            points.append([*xy, rho, q, s])

    if not tracks:
        return np.asarray(points)
    events = [(.1, .02, 1.1, .56, .01, .045),
              (.3, .01, .83, 1., .015, -.018),
              (.005, .0007, 1.2, -.62, .004, .01)]
    for q, q2, s, angle, rho, u in events:
        for t in np.linspace(-.27, .27, 71 if triple else 161):
            z = -(t + 1j*u) * np.exp(angle * 1j)
            if triple:
                m = 1 + q + q2
                points.append([z.real + q*s/(1+q), z.imag, rho, q/m, q2/m,
                               s, .67*np.cos(1.3), .67*np.sin(1.3)])
            else:
                points.append([z.real, z.imag, rho, q, s])
    return np.asarray(points)


def batches():
    rng = np.random.default_rng(45322)
    for triple in (False, True):
        for c in (0., .45, 1.):
            yield 45322, triple, c, geometries(rng, triple)
    # Use distinct lens configurations for two intermediate limb laws.
    for seed in (45323, 45324, 45325):
        rng = np.random.default_rng(seed)
        for triple in (False, True):
            for c in (.12, .72):
                yield seed, triple, c, geometries(rng, triple, tracks=False)


def covariance_stress_batches():
    """Additional binary disks, including intermediate limb coefficients."""
    for seed, repeats, coefficients in (
        (473851, 5, (0., .2, .6, 1.)),
        (573852, 3, (.08, .37, .53, .84, .97)),
    ):
        rng = np.random.default_rng(seed)
        for c in coefficients:
            points = [geometries(rng, False, tracks=False) for _ in range(repeats)]
            yield seed, False, c, np.concatenate(points)


def audit(moment_order=1, cases=None):
    print(lc._native.__file__)
    evaluate = lc._native._astrometry
    for seed, triple, c, x in (batches() if cases is None else cases):
        if triple and moment_order == 2:
            continue
        ref, ref_err, status = evaluate(x, c, 1e-5, True, True, moment_order)
        if not status[:, 1].all():
            raise RuntimeError(f"unresolved reference at {x[status[:, 1] == 0]}")
        for partials in (False, True):
            y, err, info = evaluate(x, c, 1e-4, partials, False, moment_order)
            if not info[:, int(partials)].all():
                raise RuntimeError(f"unresolved at {x[info[:, int(partials)] == 0]}")
            target = ref[:, :y.shape[1]]
            delta = np.abs(y - target)
            worst = np.max(delta / (1 + np.abs(target)))
            centroid = np.max(delta[:, 0, 1:3])
            extra = ""
            if moment_order == 2:
                cov = y[:, 0, [3, 4, 4, 5]].reshape(-1, 2, 2)
                if np.linalg.eigvalsh(cov).min() < -1e-12:
                    raise RuntimeError("image covariance is not positive semidefinite")
                combined = err[:, :, 3:] + ref_err[:, :y.shape[1], 3:]
                above = delta[:, :, 3:] > combined
                extra = (f" max_covariance={np.max(delta[:, 0, 3:]):.6g}"
                         f" above_value={np.any(above[:, 0], axis=1).sum()}"
                         f" above_partials={np.any(above[:, 1:], axis=(1, 2)).sum()}")
            print(f"seed={seed} lenses={2+triple} c={c} n={len(x)} partials={partials} "
                  f"max_scaled={worst:.6g} max_centroid={centroid:.6g}{extra}")
            np.testing.assert_allclose(y, target, atol=1e-4, rtol=1e-4, equal_nan=False)


def contact_tracks():
    # With the primary at zero, multiply the critical-curve shear equation
    # by z^2 (z-s)^2. The mapped tangent has direction exp(i phase/2).
    for q, s, rho in ((.1, 1.1, .01), (.001, 1.2, .001), (1e-5, 1.3, .0001),
                      (1e-6, 1.4, 1e-5), (.01, .8, 1e-5)):
        mass = 1/(1+q)
        points = []
        for phase in (0., 1.13):
            a = np.exp(-1j*phase)
            roots = np.roots([a, -2*a*s, a*s*s-1, 2*s*mass, -s*s*mass])
            z = roots[np.argmax(roots.real)]
            w = z - mass/z.conjugate() - (1-mass)/(z.conjugate()-s) - s*q*mass
            direction = np.exp(.5j*phase) * (1j if phase else 1)
            for step in (0., .75, .999, 1., 1.001, 1.5, 3., 10.):
                source = w + step*rho*direction
                points.append([source.real, source.imag, rho, q, s])
        yield np.asarray(points)


def audit_contacts():
    """Report rejected rows separately from the agreement of valid rows."""
    print(lc._native.__file__)
    f = lc._native._astrometry
    for x in contact_tracks():
        for c in (0., .45):
            y, err, info = f(x, c, 1e-4, True, False, 2)
            ref, ref_err, status = f(x, c, 1e-5, True, True, 2)
            print(f"rho,q,s={x[0, 2:]} c={c} n={len(x)}")
            for data, flags in ((y, info), (ref, status)):
                cov = data[flags[:, 0] != 0, 0][:, [3, 4, 4, 5]].reshape(-1, 2, 2)
                if np.any(np.linalg.eigvalsh(cov) < -1e-12):
                    raise RuntimeError("indefinite image covariance")
            for j, rows in enumerate((slice(0, 1), slice(1, None))):
                mask = (info[:, j] != 0) & (status[:, j] != 0)
                print(f"partials={bool(j)} accepted={info[:, j].sum()} "
                      f"reference={status[:, j].sum()} paired={mask.sum()}", end="")
                if not mask.any():
                    print(" no paired rows")
                    continue
                test, target = y[mask, rows, 3:], ref[mask, rows, 3:]
                delta = np.abs(test - target)
                combined = err[mask, rows, 3:] + ref_err[mask, rows, 3:]
                above = np.any(delta > combined, axis=(1, 2))
                scaled = np.max(delta / (1 + np.abs(target)))
                print(f" above_estimate={above.sum()} max_scaled={scaled:.6g}")
                np.testing.assert_allclose(test, target, atol=1e-4, rtol=1e-4, equal_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--covariance", action="store_true",
                       help="include second moments on the binary configurations")
    group.add_argument("--covariance-stress", action="store_true",
                       help="check 28,000 additional binary disks with partials and covariance")
    group.add_argument("--contacts", action="store_true",
                       help="audit binary covariance at cusps and folds including rejected epochs")
    args = parser.parse_args()
    if args.contacts:
        audit_contacts()
    elif args.covariance_stress:
        audit(2, covariance_stress_batches())
    else:
        audit(2 if args.covariance else 1)
