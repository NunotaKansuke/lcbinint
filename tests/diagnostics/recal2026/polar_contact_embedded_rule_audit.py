"""Exact rational audit of the embedded polar contact quadrature.

Derive the half-integral weights independently from Lagrange polynomials.
This checks polynomial arithmetic, not general physical error certification.
"""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]


def half_weights():
    weights = []
    for i in range(9):
        coefficients = [F(1)]
        for j in range(9):
            if j == i:
                continue
            product = [F(0)] * (len(coefficients) + 1)
            for power, coefficient in enumerate(coefficients):
                product[power] -= coefficient * F(j, i-j)
                product[power+1] += coefficient / (i-j)
            coefficients = product
        weights.append(sum(c * F(4)**(k+1)/(k+1)
                           for k, c in enumerate(coefficients))/8)
    return weights


def audit():
    weights = half_weights()
    numerators = [int(w * 113400) for w in weights]
    source = ROOT / 'src/lcbinint/magnification/adaptive_polar_impl.inc'
    tables = re.findall(r'half_weights\[9\]=\{([^}]+)\}', source.read_text())
    assert len(tables) == 2
    assert all([int(v) for v in table.split(',')] == numerators for table in tables)
    rows = []
    for power in range(17):
        g = [F(j, 8)**power for j in range(9)]
        left = sum(x*y for x, y in zip(g[:5], [7, 32, 12, 32, 7]))/180
        right = sum(x*y for x, y in zip(g[4:], [7, 32, 12, 32, 7]))/180
        lp = sum(x*y for x, y in zip(g, weights))
        rp = sum(x*y for x, y in zip(g, reversed(weights)))
        exact_left = F(1, 2)**(power+1)/(power+1)
        exact_right = (1-F(1, 2)**(power+1))/(power+1)
        if power <= 8:
            assert lp == exact_left and rp == exact_right
        actual = abs(left + right - F(1, power+1))
        indicator = 64 * (abs(left-lp) + abs(right-rp))
        assert indicator >= actual
        if power <= 5:
            assert actual == indicator == 0
        old_left = (29*g[0]+124*g[2]+24*g[4]+4*g[6]-g[8])/360
        old_right = (-g[0]+4*g[2]+24*g[4]+124*g[6]+29*g[8])/360
        rows.append(dict(power=power, absolute_error=float(actual),
                         indicator=float(indicator),
                         old_indicator=float(64*(abs(left-old_left)+abs(right-old_right))/63)))
    return dict(half_numerators=numerators, denominator=113400, rows=rows,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                certified=False,
                scope='Exact polynomials only; monomial checks are not a general error bound.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print('Exact half integrals through degree 8; Boole/indicator exact through degree 5; 17 monomial checks passed.')
