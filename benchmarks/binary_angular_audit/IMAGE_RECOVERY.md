# Point images and moving binary gradients

## Repeating the point image audit

Configure CMake with `-DLCBININT_BUILD_TESTS=ON`. From the repository root,
with Python 3.10 or newer, mpmath and NumPy installed, run

```sh
cmake --build BUILD_DIR --target test_point_images
ctest --test-dir BUILD_DIR -R '^point_images$' --output-on-failure
python3 tests/diagnostics/point_image_audit.py BUILD_DIR/test_point_images
python3 tests/diagnostics/point_image_audit.py BUILD_DIR/test_point_images --held-out
```

CTest includes nine fixed regressions. The separate Python audit solves the
elimination polynomial at 85 decimal digits and substitutes the roots into
the lens equation. It checks the count, a one-to-one match within 1e-7 in
position with matching parity, and relative errors below 1e-6 in both the
reported magnification and the sum derived from individual determinants.
The fixed grid includes mass ratios down to 1e-12 and offsets of order
1e-12 from binary caustics. The random sample uses seed 9157.

| Sample | Cases | Failures at e874070c | Failures after recovery | Max relative flux error after recovery |
| --- | ---: | ---: | ---: | ---: |
| Fixed binary | 1215 | 442 | 0 | 1.44e-7 |
| Fixed triple | 600 | 28 | 0 | 5.67e-11 |
| Random binary | 240 | 76 | 0 | 3.68e-8 |
| Random triple | 96 | 2 | 0 | 3.69e-8 |

Both builds used the same probe and reference solutions. These cases
deliberately stress ill-conditioned configurations. Their failure fractions
do not estimate the incidence in light curves. A correct signed count alone
can miss two opposite-parity images. Recovery uses a polynomial centered at
each lens, then verifies solutions in binary128. The decision to retry is
heuristic. If the new solve cannot supply a consistent set, the original
result remains in use. There is no global completeness guarantee.

A separate uniform-source check compared 45 binary epochs against
VBMicrolensing with both tolerances set to 1e-8 there and 1e-4 here.
The largest relative difference was 1.07e-6. The grid used
`(s,q) = (0.65,0.1), (1,0.001), (1.55,0.02)`, radii
`1e-6, 0.001, 0.1, 1, 3`, and times `-0.12, 0, 0.3` with
`t0=0, tE=1, u0=0.03, alpha=0.14` in VBM coordinates.

## Timing

GCC 11.5, Release, -O3, IPO off, single pinned core, diagnostics enabled.
Times in ms are totals over curves. The gradient column includes the value.
Overhead is computed from the totals for the new build.

| Curves | Old value | New value | Old gradient | New gradient | Overhead |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 static binary | 158.74 | 159.08 | 204.27 | 204.59 | 28.6% |
| 10 moving binary | 67.77 | 67.62 | 91.24 | 82.70 | 22.3% |
| 8 static triple | 78.05 | 78.24 | 93.97 | 94.18 | 20.4% |

- Static binary used the `paired.py` cases restricted to tolerance 1e-4 and
  limb coefficients 0 and 0.5. Each median pooled six alternating rounds
  of five repetitions. All returned arrays matched byte for byte.
- Moving binary used `moving.py --build BUILD_DIR --repeats 9` with
  tolerance 1e-3. Each build has two runs in ABBA order. The table averages
  their sums of per-curve medians. Required support passed at all 722
  epochs where it was requested. Valid gradients went from 6208 to 6210
  out of 6210. The two recovered epochs also have central-difference tests
  at two step sizes for each parameter in `test_algebraic_boundary_orbit.py`.
  The flag alone does not establish derivative accuracy.
- Static triple used the median of six run totals per build, each a sum of
  five-repeat medians, with tolerance 1e-3, 151 evenly spaced times from
  -0.4 to 0.6, t0=0, tE=1, alpha=0.2 and limb coefficients 0 and 0.5.
  The VBM tuples `(s, q, sep2, q2, ang, u0, rho)` were
  `(1,.1,1.5,.001,.72,.03,.003)`, `(.8,.001,1.5,1e-6,.72,.03,.001)`,
  `(1.4,.1,.9,.01,1.3,.05,.005)` and `(.75,.002,.62,.001,2.4,.1,.01)`.

These totals give no per-curve speed bound. Isolated point sources that
trigger recovery cost more. For 300 consecutive difficult inputs with
`u=i/300` for i from 0 to 299, a cached binary solve at
`s=2, q=1e-7, x=(2+u)*1e-7, y=8e-8` went from about 1.1 to 36 microseconds
per call. A triple at `s=.8, q=.001, sep2=1.5, q2=1e-9, ang=.72,
x=(1+u)*1e-5, y=2e-6` went from 14 to 97 microseconds. The old and new
magnifications differ in these sweeps.
