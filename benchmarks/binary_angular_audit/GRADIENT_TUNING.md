# Binary and triple gradient costs

The [timing matrix](gradient_tuning.csv) compares this revision with
`94fde481`. The goal is to compute a light curve and its full Jacobian
in at most 1.30 times the time for the same value-only call. Both sets
meet that goal at the median. Both exceed it when summing the case times.

| Lens | Cases | Value before → after (ms) | With gradient before → after (ms) | Median overhead after | Sum overhead before → after | Cases ≤30% after |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 119 | 274.91 → 277.72 | 447.38 → 416.37 | 20.8% | 62.7% → 49.9% | 65 |
| Triple | 23 | 42.64 → 42.02 | 61.41 → 55.72 | 7.2% | 44.0% → 32.6% | 13 |

A second run on another logical CPU in reverse order with 11 measured calls per mode
gave binary gradient sums of 456.70 → 424.46 ms and triple gradient sums
of 61.83 → 56.78 ms. Sum overheads were 50.4% and 32.2%. The binary
value time increased by 0.4% in the second run and 1.0% in the first.

An additional build with `-march=native -ffp-contract=off
-fno-math-errno` reproduced every saved output. Its binary value and
gradient sums were 296.55 and 437.59 ms. Triple sums were 50.46 and
64.39 ms. The triple ratio fell to 27.6% as the value time grew.
Both calls took longer in this separate run, so the build defaults
remain unchanged.

For wide source disks the binary gradient integrator can reuse all 15
samples in a 31-point angular rule before bisecting. The seven-parameter
call on `large_source_ld0.5_tol0.0001` went from 36.99 to 21.88 ms.
A fixed binary can also reuse the phase cover for a disk clearance test.
Large remaining costs include `broad_source`, `resonant` and the peak
tracks. The triple solver shares extended-precision endpoints across
limb samples, computes first derivatives without mixed derivatives, and
retains binary128 recovery. Contacts 0940 and 1070 and large disk 0080
still account for 8.7 ms of the 13.7 ms triple overhead.

## Matched comparison with VBMicrolensing 5.5

Each entry gives the median of VBM value time divided by native time
and the number of native wins. VBM supplies magnification only.
The gradient call computes magnification plus all seven binary or ten
triple derivatives. Agreement here concerns magnification.

| Set | Cases | Value | With gradient |
|---|---:|---:|---:|
| Binary, all timings | 119 | 5.10× (116) | 3.79× (116) |
| Binary, agreement | 115 | 5.03× (112) | 3.72× (112) |
| Triple, passing Singlepoly | 7 | 1.92× (5) | 1.16× (4) |
| Triple, passing Multipoly | 13 | 4.45× (10) | 4.16× (9) |
| Triple, passing Nopoly | 12 | 4.70× (11) | 3.91× (11) |
| Triple, fastest passing method per case | 15 | 4.56× (11) | 4.28× (10) |

VBM won both comparisons on the three binary low-q tracks at 1e-4.
On triples it won both on 0024, 0054, 0499 and 0514, plus the gradient
comparison on 0192. Four binary cases failed agreement. Eight triple
cases lacked a passing method, including cases with partial references.
The CSV retains those results. Each triple contributes only once to
the native totals.

A second binary comparison on the second CPU alternated which engine went first
from case to case, with two warm-ups and seven timed calls per mode.
Of the 115 cases with agreement, native value won 112 (median 4.30×)
and native gradient won 110 (median 3.24×). Four first warm-up calls
differed from the saved magnifications by at most 4.18e-14. Every
timed native magnification matched the saved arrays exactly.

## Numerical checks

Scaled differences use `abs(new - old) / max(1, abs(old))` componentwise.
The value-only outputs and convergence, support and status flags were
unchanged throughout the timing matrix. The largest scaled changes
in gradient-mode magnification and Jacobian were respectively
2.56e-12 and 1.44e-8 for binary, 1.68e-16 and 6.30e-11 for triple.

* The binary solver marked 32,717 of 33,199 gradients valid, up by 59
  with no losses. The remaining 482 are unverified. For all 59 new
  points we checked all seven parameters against a tighter scalar
  five-point stencil at 1e-8 absolute and relative tolerance. The
  largest difference scaled by the analytic derivative was below
  2e-5 over three steps and 3.2e-6 at the smallest step.
* On a separate set of binary caustic probes, all 7,216 magnifications
  passed the 1e-4 relative target in both modes. Valid gradients rose
  from 6,742 to 6,749 with no losses. The maximum scaled Jacobian change
  was 2.61e-9 or less. For input 3049 a central mass-ratio stencil with
  step 3e-4 times rho crosses a caustic contact. Minimizing distance on
  the critical curve gives 1.00339 source radii at the input and 0.99841
  after that step. At step 1e-4 times rho the angular and radial scalar
  stencils both give a derivative near -11.67.
* All 125 triple gradients passed the native validity checks. On the
  separate 1,768-track stress dataset (7,720 epochs, including
  timing cases), flags and value-only outputs were unchanged. Maximum
  scaled changes in gradient-mode flux and Jacobian were 5.59e-11 and
  6.86e-8 or less. These comparisons test reproducibility. The validity
  flag alone does not certify each derivative to the flux tolerance.
* Of the binary cases agreeing with VBM, 87 also have valid gradients
  at every epoch. The gradient call beat VBM value time on 84 of those
  cases, with median speed ratio 3.49×.
* Triple contact 1070 illustrates the accuracy limit. At its central
  epoch the angle derivative at relative tolerance 1e-3 was 0.874850
  in both builds. A five-point scalar stencil at 1e-7 with angular
  steps 1e-5, 3e-6 and 1e-6 radians gave 0.873674–0.873675. The
  native derivative at relative tolerance 1e-5 was 0.873676. A tighter
  gradient run at 1e-7 left some derivatives unverified in 0200, 0940,
  0972 and 1070, and returned no finite magnification candidate in 1508.
  We reproduced these limitations with the baseline.

## Reproduction

Use the [matrix instructions](LENS_MATRIX.md#how-to-reproduce-the-timing-matrix)
with `BASE` built from `94fde481` and the candidate from this revision.
Both used GCC 11.5, Release, IPO off, JAX FFI on and default CPU dispatch.
On one logical CPU of a Xeon Gold 6530, each native case pools two rounds in ABBA order with
two warm-ups and seven measured calls per round and mode. Replace the
last command with

```sh
bench report "$OUT/old" "$OUT/new" "$OUT/vbm.jsonl" --compare-gradients > "$OUT/gradient_tuning.csv"
```

The flag permits gains in gradient validity and bounds scaled changes in
gradient-mode magnification at 1e-8 and Jacobians at 1e-6. The original
exact comparison remains the default. Run `bench stress BUILD CASES_JSON OUTPUT`
for each build to compare the optional triple stress dataset. The AVX2
check used the [forced dispatch procedure](TUNING.md) on the same processor. All
119 binary gradient runs and the saved caustic arrays agreed exactly
with default dispatch.

SHA-256 digests for this run

* Baseline module `780659b2a88d6f192c69e9d577875223c4fa3439e4f5a8eaa837ee78e860fd3c`
* Candidate module `73640d589ab55e33fcd4c20bb44e9a22677b7d7853c884c82e4943b47e409437`
* Triple stress dataset `edd36c9a0a5793896aed40b9eb2e2bed21e59409b67f36979570d57aa2fed979`
