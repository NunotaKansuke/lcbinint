"""Regenerate the exact binary_discriminant_terms.inc table on stdout (SymPy)."""
from math import comb, prod

import sympy as sp
from sympy.polys.rings import ring


def terms():
    # Lenses at 0 and a with masses m and 1-m. u and v are the source
    # and its conjugate. Eliminate the conjugate image using the lens equation.
    z, a, m, u, v = sp.symbols("z a m u v")
    q = z * (z - a)
    p = z - m*a
    b, c = p + (v-a)*q, p + v*q
    lens = (z-u)*b*c - q*((1-m)*c + m*b)
    # Expand the generic quintic discriminant in a sparse integer ring.
    coeff = sp.symbols("c:6")
    generic = sum(k*z**i for i, k in enumerate(coeff))
    disc = sp.Poly(sp.discriminant(generic, z), *coeff)
    domain, A, M, X, Y = ring("a,m,u,v", sp.ZZ)
    values = [domain.from_expr(k) for k in sp.Poly(lens, z).all_coeffs()[::-1]]
    polynomial = sum(k*prod(c**p for c, p in zip(values, powers))
                     for powers, k in disc.terms())
    polynomial = polynomial.exquo(A**4 * M**2 * (1-M)**2)
    # Pair conjugate monomials, use X=Re(u), Y=Im(u)^2 and let M denote
    # the smaller mass at a. Reflect the real axis coordinate if necessary.
    real = domain.zero
    for (i, j, r, s), k in polynomial.items():
        assert polynomial[i, j, s, r] == k
        if r < s:
            continue
        n = r-s
        re = sum(comb(n, b)*X**(n-b)*(-Y)**(b//2) for b in range(0, n+1, 2))
        real += k*A**i*(1-M)**j*(X**2+Y)**s*re*(2 if n else 1)
    for (i, j, x, y), k in real.items():
        assert i <= 16 and j <= 8 and x+2*y <= 16 and abs(k) < 2**31
        yield 9*x+y, 9*i+j, int(k)


if __name__ == "__main__":
    entries = ["{%d,%d,%d}," % entry for entry in sorted(terms())]
    for index in range(0, len(entries), 7):
        print("".join(entries[index:index+7]))
