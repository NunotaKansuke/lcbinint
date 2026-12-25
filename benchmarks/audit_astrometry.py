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


def audit(moment_order=1):
    print(lc._native.__file__)
    evaluate = lc._native._astrometry
    for seed, triple, c, x in batches():
        if triple and moment_order == 2:
            continue
        ref, _, status = evaluate(x, c, 1e-5, True, True, moment_order)
        if not status[:, 1].all():
            raise RuntimeError(f"unresolved reference at {x[status[:, 1] == 0]}")
        for partials in (False, True):
            y, _, info = evaluate(x, c, 1e-4, partials, False, moment_order)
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
                extra = f" max_covariance={np.max(delta[:, 0, 3:]):.6g}"
            print(f"seed={seed} lenses={2+triple} c={c} n={len(x)} partials={partials} "
                  f"max_scaled={worst:.6g} max_centroid={centroid:.6g}{extra}")
            np.testing.assert_allclose(y, target, atol=1e-4, rtol=1e-4, equal_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--covariance", action="store_true",
                        help="include second moments on the binary configurations")
    audit(2 if parser.parse_args().covariance else 1)
