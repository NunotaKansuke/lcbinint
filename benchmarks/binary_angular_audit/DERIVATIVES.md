# Contact, method-switch and source-motion derivatives

Run the numerical audit from the repository root against a Release build.
It loads the extension from the requested directory and prints its SHA-256
digest. The source-motion tests also require pytest and JAX in x64 mode.

```sh
python3 benchmarks/binary_angular_audit/derivatives.py --build BUILD_DIR
JAX_ENABLE_X64=1 python3 benchmarks/binary_angular_audit/xallarap.py --build BUILD_DIR
JAX_ENABLE_X64=1 PYTHONPATH=BUILD_DIR python3 -m pytest -q tests/regression/test_algebraic_boundary_xallarap.py
```

## Sensitivity to integration tolerances

The primary run sets both tolerances to 1e-4. The comparison uses 1e-7
for binary and both 1e-5 and 1e-7 for triple. For each epoch marked valid on both runs,
take the maximum over components of
`abs(g - reference) / max(1, abs(reference))`. A change above 1e-4
signals sensitivity. Either solve can contribute to it.

| Sample | Epochs | Valid at 1e-4 | Valid on both | Sensitive |
| --- | ---: | ---: | ---: | ---: |
| 48 binary curves | 14408 | 14097 | 10617 | 0 |
| Binary caustic probes | 1440 | 1206 | 690 | 0 |
| 136 triple configurations | 594 | 594 | 594 | 0 |
| 28 triple configurations with rho = 1 | 140 | 140 | 140 | 0 |

All primary values converged and all required support checks passed.
The contact sample uses two critical-curve phases and source centres
offset from the mapped points by 0.95 to 1.05 radii. Do not assume
differentiability at exact limb tangency.

The first triple sample takes every thirteenth sorted input from
`evidence/triple_event_precision_20261029/inputs`. The second uses every
input with rho = 1 from the same archive. The two samples overlap.
Both comparisons gave the same counts at both reference tolerances.
The largest scaled changes were 7.95e-5 and 7.47e-6 or less, respectively.

Before the change, seven epochs in inputs 0455,
0481 and 0507 changed by more than 1e-4 across the two tolerances.
The tight solver could also fail to produce a finite candidate for
0481, 0949 and 1508 at 1e-7. The derivative stream now retains
first-order transport across tolerance changes and uses the mixed
rule as a fallback. For large disks, a narrow feature near a lens pole
can affect a mass derivative much more than the flux. The angular
integration resolves nearby poles on a hyperbolic chart and compares
two Gauss orders. Compact configurations can also move the polar
origin to the weak lens, with a full support check in the new frame.

Agreement across tolerances does not establish accuracy. For example,
in input 0452, truncating the event search in a weak-lens frame gave
a consistent but biased derivative in q. With the full search the last
epoch gives -0.667831. A centred difference of value-only calls gives
-0.667829 at tolerance 1e-10 with step 2e-9. This check is included in
`test_triple_event_precision.py`.

## Finite differences

For each binary curve take both sides of each method change, the first
and middle epochs and the maximum magnification. At these 374 epochs
all seven parameter derivatives are checked with value-only calls at
1e-8. Compare two Richardson extrapolations from three centred steps.
If their scaled difference exceeds 1e-5, a larger step is tried for
orientation, timescale or separation using only the value estimates
to decide when to retry. Of 2618 components, 119 belonged to epochs
already marked invalid. All remaining 2499 had stable estimates and
passed the 1e-4 check. The largest scaled difference was 5.09e-5.

The xallarap regression uses four source orbit models, three lens
orbit models and seven epochs. Moving lenses also include annual
and spacecraft parallax. For each parameter compare the analytic
derivative with two centred steps at value tolerance 1e-7. The 198
parameter columns cover 1386 epoch derivatives. Comparing the smaller
step with the pre-change gradients at bd6035ec gave 183 columns with
at least one error above 1e-4. After routing through the local
algebraic Jacobian and the trajectory Jacobian, both steps passed for
all columns. The largest scaled error at the smaller step fell from
0.184 to 1.58e-6. These checks share the native trajectory and value
implementation. They do not certify the full parameter domain.

The extended xallarap audit uses 101 epochs per curve. Compare two
Richardson estimates from centred steps h, h/2 and h/4 with value
tolerance 1e-8. The initial h is 1e-5 for t0 and 1e-6 times the larger
of one and the absolute parameter value otherwise. All 19,998 components
passed the 1e-5 stability and 1e-4 derivative checks. The largest scaled
derivative error was 4.76e-5 or less.

## Source motion and moving caustics

The native trajectory projection differentiates the Kepler increment
implicitly for both lens and source. A fixed parallax reference allows
reuse of the observer basis on an identical epoch grid. A reference
following t0 still requires the epoch derivative of the basis.

For rapidly changing separation, the derivative audit tests the binary
quintic discriminant over a box enclosing the source disk. A strict sign
bound excludes critical images throughout the disk. The larger exclusion
radius allows a hexadecapole trial with the existing flux and derivative
checks. On an inconclusive bound, the boundary solver retains both disk
and limb tests. To reproduce the polynomial coefficients with SymPy, run
`python3 benchmarks/binary_angular_audit/discriminant.py` and compare stdout
with `src/lcbinint/magnification/binary_discriminant_terms.inc`.

Public xallarap timings below use one pinned CPU, GCC 11.5 Release,
IPO off, JAX x64, diagnostics enabled and both tolerances set to 1e-4.
The 12 curves use `7500 + np.linspace(-7, 7, 101)`. Exclude construction
and warmup, alternate the order of the two calls across six rounds,
and take the median of round totals. Each total sums seven-call medians
per curve. The baseline ran first.

| Build | Value (ms) | Value and gradient (ms) | Valid gradients |
| --- | ---: | ---: | ---: |
| 297b62aa | 29.77 | 62.11 | 1207/1212 |
| Native source motion and disk check | 29.34 | 36.42 | 1212/1212 |

The aggregate overhead was 24.1%. A second run gave 27.8%. Repeating
the audit after the triple frame changes gave 29.54 and 37.39 ms (26.6%).
The first run's four static-lens cases alone took 4.96 and 8.72 ms
(76% overhead). Circular and Keplerian lens groups both had about 14%
overhead. These timings give no per-curve or cross-machine guarantee.

The eight static triple curves in [the image audit](IMAGE_RECOVERY.md)
took 86.53 ms for values and 104.19 ms with gradients (20.4% overhead).
These are medians of four rounds of five-call medians. The larger source
stress sample is costlier. For the 28 configurations at rho = 1 and
tolerance 1e-4, the sum of gradient calls increased from 0.56 to 0.75 s
against 297b62aa. These are medians of three passes including diagnostics
and excluding curve construction. The additional work resolves weak
components and includes retries in other frames.

## Earlier public call timing

Baseline bd6035ec and 297b62aa used GCC 11.5, Release, IPO off,
one pinned CPU, one thread and JAX x64. Exclude construction, compilation
and one warmup. Timings include Python dispatch and returned diagnostics
for the orbit and triple samples. Times are totals in ms, with gradients
including the value.

| Sample | Old value | New value | Old gradient | New gradient |
| --- | ---: | ---: | ---: | ---: |
| Static binary | 175.88 | 176.81 | 228.86 | 227.44 |
| Moving binary | 73.96 | 74.06 | 96.39 | 89.40 |
| Static triple | 86.86 | 88.27 | 105.29 | 105.00 |
| Xallarap | 2103.83 | 29.91 | 19012.5 | 62.04 |

The first three samples follow [the image audit](IMAGE_RECOVERY.md).
Static binary uses four alternating rounds of five measurements per
case from `paired.py`. Moving binary uses ABBA order with seven repeats
per case in `moving.py`. Static triple uses eight alternating rounds
of five measurements. Timings on a shared CPU can vary by a few percent.

For xallarap, use the 12 configurations from the regression with
`7500 + np.linspace(-7, 7, 101)`, diagnostic output and both tolerances
set to 1e-4. For each build sum the medians of five calls per curve.
The old path evaluated the value and separately differentiated a JAX
magnification. The new path reuses native image derivatives. This is
an end-to-end comparison of different algorithms and accuracy, with
the baseline timed first. All 1212 values converged on both builds.
The new run marked 1207 gradients valid. Its gradient overhead is
107%, above the 30% target for this sample. The static and moving
binary samples without source motion and the static triple sample
remain below 30% in aggregate.

## Local inference checks

- A noiseless SciPy least-squares recovery used 151 epochs from -0.3 to
  0.45 with VBM coordinates, linear coefficient 0.5, and
  `(t0,u0,tE,alpha,rho,q,s) = (0,.03,1,-.08,.003,.01,1.2)`.
  The triple added `(q2,sep2,ang) = (.01,.9,1.3)`. Use 1e-9 synthetic
  values, scale fractional residuals by 1000 and fit with the native
  Jacobian at 1e-4. Start with a uniform perturbation in [-1,1] from
  NumPy default_rng seed 1357 times per-parameter scales
  `(1e-4,1e-4,3e-4,5e-4,1e-4,1e-5,1e-4,1e-5,1e-4,2e-4)`.
  Each local solve took five residual and five Jacobian evaluations.
  Final scaled residual norms were 2.0e-5 and 6.5e-5 respectively.
- A NumPyro NUTS smoke test used the regression's seven-epoch
  circular-elements source with a Keplerian lens and spacecraft
  parallax. Use the noiseless 1e-7 curve, fractional uncertainty 0.002,
  and two independent standard normals perturbing xi_1 by 1e-4 and
  rho by 2e-5 at the 1e-4 fitting tolerance. With seed 137, initial
  standardized offsets zero, one chain, maximum tree depth 5, 32
  warmup and 32 retained draws, all draws were finite. There were
  zero divergences, mean acceptance 0.950 and at most seven leapfrog
  steps per retained draw. This short run only exercises the likelihood
  and its gradient. It cannot establish posterior convergence.
