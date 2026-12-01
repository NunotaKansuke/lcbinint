"""Find binary-lens projection events with exact rational arithmetic (offline).

Arguments are the separation, mass fraction at the ray origin, x and y of
the source relative to that origin, and source radius. Slopes, polynomial
discriminants, and root counts use rational arithmetic. Reported angles are
rounded to binary64. This identifies changes in the number of intersections.
"""
import argparse
import json
from fractions import Fraction
from math import atan, cos, factorial, lcm, pi, tan

from sympy import Poly, Rational, ZZ, oo, symbols
from sympy.polys.euclidtools import dup_discriminant


def projection_cuts(separation, mass, source_x, source_y, radius, *, with_counts=False,
                    with_directions=False):
    params = [Fraction(v) for v in (separation, mass, source_x, source_y, radius)]
    if not (params[0] > 0 and 0 < params[1] < 1 and params[4] > 0):
        raise ValueError("Expected positive separation and radius and 0 < mass < 1")
    scale = lcm(*(v.denominator for v in params))
    a, m, x, y, rho = (int(v * scale) for v in params)

    def multiply(z, w):
        return z[0]*w[0] - z[1]*w[1], z[0]*w[1] + z[1]*w[0]

    def sextic(slope):
        direction = (1, -slope)
        norm = 1 + slope*slope
        square = multiply(direction, direction)
        real, imag = multiply((x, y), square)
        # z = r(1 + i*slope). Clear the lens denominators to get
        # |N(r)|^2 - |D(r)|^2. D already contains the source radius.
        numer = [(m*a, 0), multiply((x*a-scale*scale, y*a), direction),
                 (-scale*(real+a*norm), -scale*imag),
                 (norm*scale**2, -slope*norm*scale**2)]
        denom = [(0, 0), (-rho*a, rho*a*slope),
                 (rho*scale*square[0], rho*scale*square[1])]
        coeff = [0]*7
        for sign, terms in ((1, numer), (-1, denom)):
            for j, (u, v) in enumerate(terms):
                for k, (w, h) in enumerate(terms):
                    coeff[j+k] += sign*(u*w + v*h)
        return coeff[::-1]

    # The r^j coefficient has slope degree <= j. The discriminant of a
    # sextic has weighted degree 30. The 32nd sample checks reconstruction.
    t = symbols("t")
    values = [dup_discriminant(sextic(i), ZZ) for i in range(32)]
    check = values.pop()
    disc, basis = Poly(0, t), Poly(1, t)
    for j in range(31):
        disc += basis.mul_ground(Rational(values[0], factorial(j)))
        values = [v-u for u, v in zip(values, values[1:])]
        basis *= Poly(t-j, t)
    if disc.eval(31) != check or disc.is_zero:
        raise ArithmeticError("Degenerate or inconsistent discriminant")
    projected = disc.exquo(Poly((1+t*t)**7, t))
    intervals = [pair for pair, _ in projected.sqf_part().intervals(eps=Rational(1, 10**14))]
    def counts(slope):
        p = Poly.from_list(sextic(slope), gens=t)
        return p.count_roots(0, oo), p.count_roots(-oo, 0)

    # One rational witness in every connected component of the slope axis.
    samples = [0]
    if intervals:
        samples = [intervals[0][0]-1]
        samples.extend((hi+lo)/2 for (_, hi), (lo, _) in zip(intervals, intervals[1:]))
        samples.append(intervals[-1][1]+1)

    counts_by_interval = [counts(slope) for slope in samples]
    cuts = []
    for i, (lo, hi) in enumerate(intervals):
        angle = atan(float((lo+hi)/2))
        for side in range(2):
            if counts_by_interval[i][side] != counts_by_interval[i+1][side]:
                cuts.append((angle + side*pi) % (2*pi))
    # Crossing infinite slope swaps the sign of the signed radial coordinate.
    for side in range(2):
        if counts_by_interval[-1][side] != counts_by_interval[0][1-side]:
            cuts.append(pi/2 + side*pi)
    cuts.sort()
    if not with_counts and not with_directions:
        return cuts
    # The positive ray is the negative signed-r half of the line when
    # cos(theta)<0. Its midpoint is strictly interior to the exact event
    # angles for the fixtures in check_projection_contacts.py.
    edges = [0., *cuts, 2*pi]
    midpoint_counts = []
    for lo, hi in zip(edges, edges[1:]):
        mid = (lo+hi)/2
        midpoint_counts.append(int(counts(Fraction(tan(mid)))[int(cos(mid)<0)]))
    if with_directions:
        # One representative of each distinct real projective root on
        # [-pi/4, 3pi/4). Count the direction at infinite slope when the
        # leading coefficient of the homogeneous degree-16 form vanishes.
        directions = []
        for lo, hi in intervals:
            offset = pi if (lo+hi)/2 < -1 else 0.
            directions.append((atan(float(lo))+offset, atan(float(hi))+offset))
        if projected.degree() < 16:
            directions.append((pi/2, pi/2))
        return cuts, midpoint_counts, sorted(directions)
    return cuts, midpoint_counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("separation", "mass", "source_x", "source_y", "radius"):
        parser.add_argument(name, type=float)
    print(json.dumps(projection_cuts(**vars(parser.parse_args()))))
