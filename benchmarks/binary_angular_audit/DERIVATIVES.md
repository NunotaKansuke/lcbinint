# Contact, method-switch and source-motion derivatives

Run the numerical audit from the repository root against a Release build.
It loads the extension from the requested directory and prints its SHA-256
digest. The source-motion tests also require pytest and JAX in x64 mode.

```sh
python3 benchmarks/binary_angular_audit/derivatives.py --build BUILD_DIR
JAX_ENABLE_X64=1 PYTHONPATH=BUILD_DIR python3 -m pytest -q tests/regression/test_algebraic_boundary_xallarap.py
```

## Sensitivity to integration tolerances

The primary run sets both tolerances to 1e-4. The comparison uses 1e-7
for binary and 1e-5 for triple. For each epoch marked valid on both runs,
take the maximum over components of
`abs(g - reference) / max(1, abs(reference))`. A change above 1e-4
signals sensitivity. Either solve can contribute to it.

| Sample | Epochs | Valid at 1e-4 | Valid on both | Sensitive |
| --- | ---: | ---: | ---: | ---: |
| 48 binary curves | 14408 | 14097 | 10617 | 0 |
| Binary caustic probes | 1440 | 1206 | 690 | 0 |
| 136 triple configurations | 594 | 594 | 589 | 7 |

All primary values converged and all required support checks passed.
The contact sample uses two critical-curve phases and source centres
offset from the mapped points by 0.95 to 1.05 radii. Do not assume
differentiability at exact limb tangency.

The triple sample takes every thirteenth sorted input from
`evidence/triple_event_precision_20261029/inputs`. The seven sensitive
rows are in three near-collinear or clustered configurations. The entries
below use zero-based epoch indices and the largest discrepancy per epoch.

| Input | Epoch and component | Largest scaled change |
| --- | --- | ---: |
| 0455 | 1 s, 2 t0 | 3.33e-4 |
| 0481 | 4 rho | 2.37e-3 |
| 0507 | 1 ang, 2 s, 3 s, 4 alpha | 2.69e-4 |

At 0481 the radius derivative was 7.862970 at 1e-4, 7.844369 at
1e-5 and 7.862974 at 1e-6 and 1e-7 for the isolated epoch. Some
differences of nearby scalar values also changed with the mesh.
A separate 1e-7 multi-epoch run could not return a finite candidate
for every epoch of 0481, 0949 and 1508. These results leave triple
accuracy unresolved in this regime. No triple tolerance or validity
criterion was changed.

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

## Public call timing

Baseline bd6035ec and the updated package used GCC 11.5, Release, IPO off,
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
