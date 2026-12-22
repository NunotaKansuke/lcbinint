# Binary ray counts and triple contact derivatives

The [native timings](ray_and_contact.csv) compare this change with
`ce02623e`. The gradient call returns magnification and all seven binary
or ten triple derivatives. Overhead is the gradient time divided by the
value time, minus one.

| Lens | Cases | Value before → after (ms) | With gradient before → after (ms) | Median overhead after | Sum overhead before → after | Cases ≤30% after |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 119 | 288.72 → 254.82 | 433.70 → 393.47 | 22.4% | 50.2% → 54.4% | 63 |
| Triple | 23 | 43.46 → 43.31 | 57.65 → 57.56 | 8.3% | 32.6% → 32.9% | 13 |

Both medians meet the 30% target. Neither ratio of sums meets it.
The binary value path gained more than the gradient path. For example,
`close_peak_ld0.0_tol0.0001` went from 4.93 to 2.35 ms for values
and from 11.39 to 6.17 ms with gradients. A second run on another logical
CPU with the candidate first and 11 measured calls per mode gave binary
gradient sums of 429.75 → 395.45 ms and triple sums of 58.32 → 59.09 ms.
The triple timing difference changed sign between runs.

## Binary signs

When we need only the root count, we can subdivide the Bernstein
coefficients at dyadic midpoints in fixed point. A conservative sign
guard covers the polynomial majorant and integer rounding. Unresolved
signs, extreme scales and requests for isolating intervals use the
existing algorithm. All saved binary arrays matched exactly across the
119 tracks and the separate 7,216 caustic probes. Both modes met the
1e-4 relative magnification target on all probes. The solver marked
6,749 of those gradients valid.

## Triple contacts

For real folds with limb darkening, we keep the same quadrature nodes
and interpolate the physical endpoint velocities across the panel.
Internal boundary terms cancel in the integral. This avoids large
opposing terms from differentiating an auxiliary coordinate scale when
neighbouring events approach one another.

The table shows the central derivative with respect to `alpha` in
radians. The [regression test](../../tests/regression/test_triple_ld_radial_resolution.py)
uses the same engine's scalar path at relative tolerance 1e-7 with a
five-point stencil at steps 1e-5 and 3e-6 radians. Both estimates agree
with each new derivative to within 1e-5 in absolute terms.

| Case | Gradient rtol | Before | After | Scalar stencil at 3e-6 |
|---|---:|---:|---:|---:|
| 0830 | 1e-3 | 0.17988031 | 0.12303931 | 0.12304057 |
| 1070 | 1e-3 | 0.87485024 | 0.87367380 | 0.87367451 |
| 1395 | 1e-3 | -0.00227662 | 0.00125159 | 0.00125109 |
| 1515 | 1e-4 | 0.161780 | 0.17160639 | 0.17161069 |

All timed magnifications and flags matched exactly. The largest
scaled Jacobian change was 1.18e-3 in 1070. Cases 0940 and 1070 exceed
the earlier 1e-6 comparison limit. We retained that limit in the
benchmark and checked the derivatives separately.

On the optional triple stress set (1,768 tracks, 7,720 epochs), all
value-only outputs and all flags matched. Gradient-mode magnifications
changed on 16 tracks by at most 1.57e-11 scaled. Jacobians changed on
643 tracks, including 42 above 1e-6 scaled. The largest change was the
mass-ratio derivative in 0452 at time 1, from -1.861 to -0.452 at
relative tolerance 1e-3. Both builds gave -0.668 at 1e-6. In 0188 at
the sixth epoch, the new derivative 0.263 was slightly farther from a
tighter scalar estimate of 0.334 than the previous 0.267. In 0482 at
time -0.2 both builds marked the gradient invalid at 1e-5. Derivatives
for very small mass ratios remain sensitive to integration accuracy.
A valid flag alone does not establish derivative accuracy.

Of the 42 tracks above the comparison limit, 19 had their largest
scaled change in an angle. At scalar rtol 1e-7, the new derivative
was closer to the five-point estimate for both step sizes on 15 tracks.
In 0595 and 1035 the comparison depended on step size. At scalar rtol
1e-9, 17 of 19 favoured the new derivative at all three steps
(1e-5, 3e-6 and 1e-6 radians). In 1130 and 1310 the new
derivative was farther away at both tolerances. At rtol 1e-9 and
step 3e-6, absolute errors grew from 0.000146 to 0.000236 in 1130
and from 0.000513 to 0.000844 in 1310.

At gradient rtol 1e-7 both builds left some gradients unverified in
0200, 0940, 0972 and 1070. Neither returned a finite magnification
candidate for 1508 at that tolerance.

## Reproduction

Use the native and combine steps of the [matrix protocol](LENS_MATRIX.md#how-to-reproduce-the-timing-matrix)
with GCC 11.5, Release, IPO off, JAX FFI on and default dispatch.
Both builds ran on the same logical CPU of a Xeon Gold 6530. Each CSV
time is the median of the pooled 14 thread CPU times per case and mode
in ABBA order. The final two columns are the maximum componentwise
`abs(new - old) / max(1, abs(old))` for gradient-mode magnification
and Jacobian. Use `bench stress BUILD CASES_JSON OUTPUT` on each build
for the optional stress comparison.

SHA-256 digests

* Baseline module `73640d589ab55e33fcd4c20bb44e9a22677b7d7853c884c82e4943b47e409437`
* Candidate module `b7016351dbb157f3af2d6f5dfe501da583b0b878d0a1688ca34f7148c59f0f84`
* Triple stress dataset `edd36c9a0a5793896aed40b9eb2e2bed21e59409b67f36979570d57aa2fed979`
