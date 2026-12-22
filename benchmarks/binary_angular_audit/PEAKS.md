# Binary peak gradients

The [timing matrix](LENS_MATRIX.md#how-to-reproduce-the-timing-matrix)
compares the peak changes with `cdf7d5d3`. The first run pooled two
rounds in ABBA order on one logical CPU. Each round alternated the
order of value and gradient calls, discarded two warmups and timed
seven calls per mode using thread CPU time. The repeat ran the candidate
first on a second logical CPU with eleven measured calls. Both builds
used GCC 11.5, Release, IPO off, JAX FFI on, identical inputs and
tolerances. Times below sum the per-track medians in milliseconds.

| Tracks | Count | Value before → after | Gradient before → after | Repeat gradient before → after |
|---|---:|---:|---:|---:|
| planet_peak | 6 | 27.64 → 27.46 | 54.90 → 49.07 | 55.23 → 50.27 |
| resonant | 2 | 20.19 → 21.11 | 30.29 → 29.35 | 30.63 → 28.92 |
| close_peak | 6 | 14.55 → 14.51 | 33.91 → 32.91 | 33.18 → 33.75 |
| All binary | 119 | 257.51 → 259.08 | 372.42 → 359.34 | 379.82 → 369.25 |
| All triple | 23 | 43.94 → 43.87 | 57.90 → 58.13 | 57.39 → 58.03 |

Binary gradient overhead fell from 44.6% to 38.7% by ratio of sums
(44.9% to 39.9% on repeat). The median was 21.1%, with 68 of 119
tracks at or below 30%. Triple overhead was 32.5% by ratio of sums
and 9.5% by median. Both sums remain above the 30% target.
The change in close_peak time reversed on repeat.

## Numerical checks

On narrow images the derivative can lose precision when the two sides
of the image cancel. We compute the offset once in extended precision,
enforce equal distance to the source center at the two ends and reuse
the radial divided difference at each sample. The ring test in
`test_core` checks the analytic position derivative. For continued
folds at source radii of at least 0.001, the gradient path predicts
a seed in double precision and retains the extended precision checks
and original seed as a fallback.

All value-only outputs, status flags and gradient validity masks in
the matrix were identical. Binary retained 32,717 valid gradients in
33,199 epochs. Triple outputs were identical. Scaling each change by
max(1, absolute baseline), the maximum binary magnification change with
gradients was 1.70e-12 or less. The largest derivative change was
1.43e-5 overall and 3.82e-6 on valid epochs. The existing 1e-6
comparison against the old Jacobian therefore fails. Of 52 entries
above the threshold, 16 were valid, all separation derivatives on
`planet_peak_ld0.9_tol0.001`.

For those 16 entries we used the same engine's scalar five-point
central differences at absolute and relative tolerances of 1e-8.
Errors below use max(1, absolute stencil estimate) as denominator.
The stencil itself varies with step size.

| Step in separation | Median error before → after | Improved epochs |
|---:|---:|---:|
| 8e-4 | 2.17e-6 → 3.55e-7 | 16 |
| 5e-4 | 2.17e-6 → 2.31e-7 | 16 |
| 3e-4 | 2.37e-6 → 1.82e-7 | 14 |
| 2e-4 | 2.09e-6 → 5.05e-7 | 15 |
| 1e-4 | 2.03e-6 → 4.58e-7 | 12 |

All 7,216 caustic samples met the 1e-4 magnification target in both
modes. The two limb settings retained 3,377 and 3,372 valid gradients.
The largest scaled change on valid derivatives was below 3.3e-8.

A separate angular grid used s in {0.77, 1.03, 1.4}, q in {2e-5, 4e-4},
rho in {7e-5, 2e-4, 5e-4}, limb coefficients 0.35 and 0.85, u0 = rho/2,
alpha = 0.8 radians, t0 = 0 and tE = 1. For each combination we sampled
41 evenly spaced epochs from -12 rho to 12 rho with both tolerances
at 1e-4. All 1,476 magnifications converged. Valid gradients increased
from 1,171 to 1,172 with no losses. At the newly valid epoch, all seven
derivatives agreed with scalar five-point differences to within 3.3e-7
scaled by max(1, absolute derivative). We used the same 1e-8 scalar
tolerances and steps of 1e-3, 3e-4 and 1e-4 times q for mass ratio,
rho for t0, u0 and radius, and unity for the other parameters.
