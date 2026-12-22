# Gradient cost on long angular sectors

The four broad and large source tracks accounted for 102.60 ms of
409.42 ms with gradients in `720c7161`. Starting long sectors on smaller
panels cut those four calls to 80.92 ms in total. The other 115 calls
went from 306.82 to 302.05 ms. Their timing difference reversed on
another CPU.

| 401-epoch track | Limb coefficient | Gradient nodes before → after | Gradient ms before → after | Value ms before → after |
|---|---:|---:|---:|---:|
| broad_source | 0 | 71,285 → 54,137 | 29.20 → 21.36 | 23.80 → 24.81 |
| broad_source | 0.5 | 71,054 → 54,117 | 39.78 → 29.60 | 28.85 → 30.12 |
| large_source | 0 | 36,892 → 30,877 | 11.60 → 10.24 | 11.67 → 11.03 |
| large_source | 0.5 | 36,892 → 30,877 | 22.02 → 19.71 | 15.10 → 15.45 |

The solver skips coarse panels for wide sources with one occupied
radial interval over more than half a turn. It starts with two panels,
or four for sweeps over three quadrants when the heavier lens is more
than half an Einstein radius from the origin. The embedded error tests,
maximum depth and contact checks remain in force. The value-only call
uses its original subdivision and can take longer than a gradient call
that skips the coarse estimates.

## Matched measurements

The [matrix protocol](LENS_MATRIX.md#how-to-reproduce-the-timing-matrix)
used GCC 11.5, Release, IPO off, JAX FFI on and the default CPU dispatch
on a Xeon Gold 6530. Both builds used identical inputs and tolerances.
The first run pooled two rounds in ABBA order, seven measured calls
per mode per round. The repeat used a different logical CPU, candidate
first, with 11 measured calls per mode. Each sum adds one median thread
CPU time per track. Node counts sum `node_evaluations` from a separate
`model.info(..., with_gradient=True)` call on the same inputs.

| 119 binary tracks | Value ms | Gradient ms | Overhead of sums | Median overhead |
|---|---:|---:|---:|---:|
| First run, baseline | 265.67 | 409.42 | 54.1% | 23.7% |
| First run, candidate | 266.27 | 382.97 | 43.8% | 21.7% |
| Repeat, baseline | 262.08 | 404.43 | 54.3% | 19.7% |
| Repeat, candidate | 271.14 | 393.74 | 45.2% | 20.3% |

The four tracks improved by 21.1% and 22.0% with gradients. In the
repeat their sum went from 103.18 to 80.50 ms. The overall 30% target
remains open. In the first run six `planet_peak` tracks still added
27.80 ms for gradients. All 23 triple control tracks returned identical
arrays in the two builds. Triple gradient sums were 58.83 → 60.05 ms
and 57.35 → 60.32 ms. This change only affects binary gradient calls.

## Numerical checks

Use the [native comparison](lens_matrix.py) with `--compare-gradients`.
All value-only outputs and flags matched on the timing matrix. Maximum
scaled changes in binary gradient-mode magnification and Jacobian were
7.72e-16 and 1.26e-12, using `abs(new - old) / max(1, abs(old))`.
On the 7,216 separate caustic probes, the same 6,749 gradients were
valid. Both modes met the 1e-4 relative magnification target throughout.
The largest scaled Jacobian change there was below 7.3e-12.

Two further binary grids used VBM coordinates, the angular chart, unit
Einstein time, zero peak time and 1e-4 absolute and relative tolerances.
Take the Cartesian products below, retaining only
`rho² > q/(1+q)` and `2 rho < abs(s - 1/s)`. Sample each track evenly
from -1.5 rho through 1.5 rho, including both endpoints.

| Grid | s | q | rho | Limb | u0/rho | alpha (rad) | Samples |
|---|---|---|---|---|---:|---:|---:|
| Development | .35, .6, .8, 1.4, 2 | 1e-5, 1e-4, 1e-3, 1e-2 | .025, .05, .15, .45 | 0, .5, .9 | .1 | .7 | 41 |
| Held out | .45, .51, .65, .7, .9, 1.25, 1.8 | 3e-5, 3e-4, 3e-3 | .012, .04, .12, .3 | .25, .75, 1 | .2 | 1.1 | 33 |

All 12,357 magnifications converged. Starting with quarters even for
small offsets lost two valid gradients at separation 0.35. The final
rule retained all 6,934 valid gradients on the development grid and
increased the held-out count from 5,181 to 5,183. The largest scaled
Jacobian change was below 7e-11. At both newly valid epochs we checked
all seven parameters against the same engine's scalar five-point stencil
at tolerance 1e-8. Steps were 1e-3, 3e-4 and 1e-4 times q for the mass
ratio, unity for angle and Einstein time, and rho otherwise. The maximum
difference scaled by the analytic derivative was below 2.2e-6.
