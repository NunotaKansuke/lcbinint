"""Compare cold point magnifications and retained images with 85-digit roots.

Run with the path to the CMake test_point_images executable. Requires mpmath.
The optional held-out sample also uses NumPy.
The elimination polynomial and lens equation are evaluated independently of
the native code. The finite grid is a stress test, not a global proof.
"""
import argparse
from functools import reduce
from itertools import permutations
from math import cos, isfinite, sin
from pathlib import Path
import subprocess

import mpmath as mp


def mul(p, q):
    a = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            a[i+j] += x*y
    return a


def add(p, q):
    n = max(len(p), len(q))
    return [x+y for x, y in zip(p+[0]*(n-len(p)), q+[0]*(n-len(q)))]


def prod(polynomials):
    return reduce(mul, polynomials, [1])


def omitted(p, i):
    return prod(p[:i]+p[i+1:])


@mp.workdps(85)
def solve(case):
    s, q, x, y, r, h, angle = case
    w = mp.mpc(x, y)
    if h == 0:
        # Match the native reciprocal mass-ratio input and lens-plane origin.
        s, q = mp.mpf(s), 1/mp.mpf(1./q)
        poles = [s, 0]
        masses = [1/(1+q), q/(1+q)]
        w += s*masses[0]
    else:
        # The native triple solver receives projected binary64 coordinates.
        center = q*s/(1+q)
        poles = [mp.mpf(center), mp.mpf(-s/(1+q)),
                 mp.mpc(center-r*cos(angle), -r*sin(angle))]
        masses = [mp.mpf(k/(1+q+h)) for k in (1, q, h)]

    linear = [[-a, 1] for a in poles]
    denominator = prod(linear)
    numerator = mul([mp.conj(w)], denominator)
    for i, mass in enumerate(masses):
        numerator = add(numerator, mul([mass], omitted(linear, i)))
    factors = [add(numerator, mul([-mp.conj(a)], denominator)) for a in poles]
    polynomial = mul([-w, 1], prod(factors))
    for i, mass in enumerate(masses):
        polynomial = add(polynomial, prod([[-mass], denominator, omitted(factors, i)]))

    images = []
    for z in mp.polyroots(polynomial[::-1], maxsteps=400, extraprec=600):
        residual = abs(z-w-sum(k/mp.conj(z-a) for a, k in zip(poles, masses)))
        if residual > mp.mpf("1e-40"):
            continue
        det = 1-abs(sum(k/(z-a)**2 for a, k in zip(poles, masses)))**2
        images.append((complex(z), float(det)))
    if sum(1 if det > 0 else -1 for _, det in images) != 1-len(poles):
        raise ArithmeticError(f"Reference parity failure at {case}")
    return images


def cases():
    for s in (.02, .1, .5, .8, .999, 1., 1.001, 1.2, 2., 10., 50.):
        for q in (1., .1, .001, 1.e-5, 1.e-7, 1.e-9, 1.e-10, 1.e-12):
            for z in (.08+.1j, -.1+0j, 1.e-7j, 1.+2j, 2.e-7+8.e-8j,
                      .05*q+.1j*q, .25*q-.02j*q, .001+.0001j, 1.e-9+1.e-10j,
                      1.e-12+1.e-13j, 1/s-s+.1j*q**.5, 1/s-s+.91*q**.5-.09j*q**.5):
                yield s, q, z.real, z.imag, 0, 0, 0
    for s in (.1, .8, 1., 1.2, 2., 10.):
        for q in (.1, .001, 1.e-6, 1.e-9, 1.e-12):
            for h in (.01, 1.e-6, 1.e-9, 1.e-12):
                for z in (.08+.1j, -.1+0j, 1.+2j, 1.e-5+2.e-6j, .001+.0001j):
                    yield s, q, z.real, z.imag, 1.5, h, .72

    # Map critical curves to the source plane at two phases. Probe both
    # sides of each caustic point, including the on-axis cusps.
    with mp.workdps(85):
        for s, q in ((1., .1), (.5, .001), (2.5, .01), (1., 1.e-7), (1.2, 1.e-5)):
            a, k = mp.mpf(s), 1/mp.mpf(1/q)
            m = 1/(1+k)
            for phase in (0., .74):
                u, v = [a*a, -2*a, 1], [0, 0, 1]
                p = add(prod([[-mp.exp(1j*phase)], u, v]), add(mul([m], v), mul([k*m], u)))
                for z in mp.polyroots(p[::-1], extraprec=400, maxsteps=400):
                    w = z-a*m-m/mp.conj(z-a)-k*m/mp.conj(z)
                    for delta in (-1.e-9, 1.e-9, -1.e-12, 1.e-12):
                        yield s, q, float(w.real+delta), float(w.imag+.3*delta), 0, 0, 0


def held_out():
    import numpy as np

    rng = np.random.default_rng(9157)
    for n, count in ((2, 240), (3, 96)):
        for _ in range(count):
            s, q, r, h = 10.**rng.uniform([-1.3, -12, -1.3, -12], [1.3, 0, 1.3, 0])
            angle, direction = rng.uniform(-np.pi, np.pi, 2)
            z = 10**rng.uniform(-11., .5)*np.exp(1j*direction)
            if n == 2:
                r = h = angle = 0
            yield tuple(map(float, (s, q, z.real, z.imag, r, h, angle)))


def compare(case, line, reference):
    flux, count, *raw = map(float, line.split())
    if not all(map(isfinite, (flux, count, *raw))):
        raise ArithmeticError(f"Nonfinite native output at {case}")
    images = [(complex(x, y), det) for x, y, det, _ in zip(*[iter(raw)]*4, strict=True)]
    if count != len(reference) or len(images) != count:
        raise ArithmeticError(f"Image count mismatch at {case}")
    if not any(all(abs(z-w) < 1.e-7 and det*jac > 0
                   for (z, det), (w, jac) in zip(order, reference))
               for order in permutations(images)):
        raise ArithmeticError(f"Position or parity mismatch at {case}")
    expected = sum(1/abs(det) for _, det in reference)
    total = sum(1/abs(det) for _, det in images)
    error = max(abs(flux/expected-1), abs(total/expected-1))
    if error > 1.e-6:
        raise ArithmeticError(f"Relative magnification error {error} at {case}")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--held-out", action="store_true",
                        help="use 336 log-uniform random cases instead of the fixed grid")
    args = parser.parse_args()
    grid = list(dict.fromkeys(held_out() if args.held_out else cases()))
    inputs = "".join(" ".join(map(str, case))+"\n" for case in grid)
    result = subprocess.run([args.probe.resolve(), "--probe"], text=True, input=inputs,
                            capture_output=True, check=True)
    errors = {"binary": [], "triple": []}
    for case, line in zip(grid, result.stdout.splitlines(), strict=True):
        errors["triple" if case[5] else "binary"].append(compare(case, line, solve(case)))
    for name, values in errors.items():
        print(name, len(values), "max relative flux difference", max(values))


if __name__ == "__main__":
    main()
