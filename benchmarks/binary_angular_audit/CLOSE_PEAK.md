# Checking binary gradients near the peak

At a relative tolerance of 1e-4 and a limb coefficient of 0.5,
`close_peak` used the full angular integral at 37 of 161 epochs for
values and 94 for gradients in `4defe001`. The gradient selector
checked a hexadecapole expansion against a separate disk rule at
73 epochs. Only 16 of those checks accepted the expansion.

The check still samples two Gaussian radii and twelve angles per radius.
For three centre images, a continuous caustic cover can prove that the
number of images stays constant across the disk. On GCC x86-64 with
AVX-512F, AVX-512DQ and FMA, the solver can then follow each centre
image to eight samples at once. It checks lens residuals, Newton
corrections, parity, distance between images and distance from a
singular Jacobian. The quintic solver handles failed checks, relative
tolerances below 1e-5 and decisions within 10% of the acceptance
threshold. The check only selects the integration method. The returned
hexadecapole derivatives still come from the original 13 samples.

## Measured CPU time

The [matrix protocol](LENS_MATRIX.md#how-to-reproduce-the-timing-matrix)
compares against `4defe001` with GCC 11.5, Release, IPO off, JAX FFI on
and default CPU dispatch. Both builds ran on the same logical CPU with
matched inputs and tolerances. Each entry sums per-track medians of
thread CPU time in milliseconds, excluding two warmups. The first run
pooled two rounds per build in ABBA order with seven measurements per
round. The repeat used a second logical CPU, candidate first, with
eleven measurements per mode.

| Tracks | Value before → after | Gradient before → after | Repeat gradient before → after |
|---|---:|---:|---:|
| close_peak (6) | 14.47 → 14.61 | 33.19 → 31.87 | 33.25 → 30.79 |
| All binary (119) | 257.56 → 254.51 | 359.98 → 349.64 | 357.39 → 352.08 |
| All triple (23) | 43.34 → 43.43 | 57.79 → 58.20 | 56.45 → 58.27 |

Three further ABBA rounds on the six peak tracks alone gave 32.71 →
31.13 ms with gradients, summing per-track medians over six batches
of 21 calls per build. Individual timings varied. For example, the
two tracks with limb coefficient 0.9 were 2.0% slower in the first
matrix and 7.1% faster on repeat. The change is specific to binary
gradient selection. Binary gradient overhead by ratio of sums was
37.4% and 36.7%. The six peak tracks still cost 118% and 115% extra.

## Numerical checks

All saved numerical outputs and flags matched exactly for both matrices
and the 7,216 caustic samples. All caustic magnifications met the 1e-4
target in both modes. On an additional 3,936 epochs, magnification,
gradient, validity, convergence and node counts also matched exactly.
There were 3,877 valid gradients. This grid used all combinations of

- (s, q) in {(0.35, .002), (0.55, .0001), (0.72, .01), (0.92, .0002),
  (1.1, .001), (1.65, .003), (0.6, 500), (1.22, .4)}
- rho in {1e-4, 5e-4, .002}, limb coefficients 0 and .7, and equal
  absolute and relative tolerances of 1e-3 or 1e-4
- 41 equally spaced epochs from -32 rho to 32 rho for each track, with
  u0 = 7 rho, t0 = 0, tE = 1 and alpha = 0.3 radians in VBM coordinates.

The regression test `test_close_peak_gradient_check_on_both_sides_of_hex_cutoff`
checks four accepted and two rejected expansions. For all seven parameters
it compares against five-point scalar differences with two step sizes
and solver tolerances of 1e-9. The maximum difference divided by
max(1, absolute stencil estimate) was below 4.3e-5.
