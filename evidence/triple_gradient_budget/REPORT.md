# Triple gradient cost reduction

## Result and scope

The requested target is value plus all eight canonical geometry derivatives <= 1.3 times value-only cost at identical input/tolerance. It remains unmet on this matrix: 0/16 conditions meet it. No tolerance was relaxed to change that result. The implementation is an improvement phase, not completion of the 30% target. Baseline is the preceding accepted-but-uncommitted `triple_gradient_curve_profile` implementation, not the older b4fc6779 binary. Baseline native extension identity was checked before rebuild (`baseline-extension.json`).

## Adopted changes

1. Prepared support now accepts an explicit no-omission policy. Both direct and light-curve gradient adapters reuse the existing lens tree, validated image-seed continuation and complete projected events. Gradients retain every image; incomplete support keeps the full physical fallback. Value callers keep their original default omission policy.
2. Current event counts, midpoint witnesses and event-free-band topology are reused in gradient panels. These are geometric certificates independent of parameter differentiation. Component IFT disks can partition the gradient support; no previous-source completeness result is accepted.
3. Event-centre quad Newton/proof first uses the physical rational jet. The old route rebuilt a cleared sextic at each step and proof. Both paths target the same physical stationary root; the original box, unique inclusion and fallback checks remain. The pre-change isolated event-centre probe measured about 6–9 ms for 8–12 events (`event-cost-before.json`); this probe is not an end-to-end speedup estimate.
4. Optional material radial coordinates differentiate event-cut positions and the map Jacobian. Moving endpoints are implicit derivatives of the physical event equation. The radial R derivative is composed into physical parameter jets, including local quad samples and angular repairs. Splits inherit the same affine velocity field; retained derivative samples reject changed coordinate velocities. Isolated two-event image branches use this route; multi-event uniform bands retain the previous fixed-coordinate segmentation. Duplicate cut radii or nonfinite event velocities retain the fixed-coordinate route.
5. Nested errors are estimated for the normalized derivative observable. In particular rho differentiates both area and source-area normalization; their correlated quadrature differences are combined before taking magnitudes. The angular estimator includes map-Jacobian motion as well. The existing difference safety/detail floor and final convergence tests remain. Explicit rounding padding covers subtraction in rho normalization. Raw manually constructed integrals retain the previous conservative normalization rule.
6. Gradient refinement compares radial/inner error fractions in each derivative's requested units rather than alternating degrees. Radial-dominated gradient error can split a panel at radial level six without first increasing the angular level to seven; children retain the parent angular level. The expanded matrix caught an intermediate refinement-budget failure at one near-contact large/LD point (four timed calls across both tolerances). Those failing data are preserved in pre-radial-split; they are not excluded from the final matrix. The unchanged 160-refinement budget now succeeds. Existing samples remain retained. Quad angular endpoint Newton uses the rational physical ray, with the original angular solver as a warm-started fallback.

The value instantiation executes no parameter-derivative loop. The value quadrature, tolerance, backend default and physical phi are unchanged. Strict references retain full support; no new completeness cache across source positions or cached flux was added.

## Matched public API timing

Separate verified native builds, CPU0, OPENBLAS_NUM_THREADS=1, one task numerical worker active during measurements, no concurrent compilation. READY after imports, per-condition untimed warmup, alternating engine and API order, four paired batches per condition. Direct calls and curve calls see identical physical points; point timers include frame conversion/Python dictionaries, curve timers include coordinate conversion, epoch loop and diagnostics. Construction/import are outside timers. Eight epochs per value batch; four per gradient batch. This is a warm short-batch test, not a long-trajectory/cold-start claim. All calls must converge and old/new flux must agree within twice the requested relative tolerance. Direct/curve flux agreement is also checked within requested tolerance.

### Values plus geometry derivatives

| Case | rtol | LD u | Old direct ms/point | New direct ms/point | Paired speedup | Curve speedup |
|---|---:|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 14.718 | 2.974 | 4.99x | 4.79x |
| regular | 0.001 | 0.5 | 25.252 | 7.279 | 3.43x | 3.32x |
| regular | 0.0001 | 0 | 13.763 | 3.158 | 4.45x | 4.17x |
| regular | 0.0001 | 0.5 | 26.864 | 7.936 | 3.34x | 3.60x |
| contact | 0.001 | 0 | 24.691 | 5.425 | 4.33x | 4.94x |
| contact | 0.001 | 0.5 | 36.647 | 18.312 | 2.00x | 2.09x |
| contact | 0.0001 | 0 | 33.591 | 7.308 | 4.59x | 4.63x |
| contact | 0.0001 | 0.5 | 72.377 | 33.445 | 2.17x | 2.19x |
| large | 0.001 | 0 | 42.199 | 8.034 | 5.20x | 5.26x |
| large | 0.001 | 0.5 | 369.176 | 97.080 | 3.80x | 3.77x |
| large | 0.0001 | 0 | 47.677 | 9.745 | 4.89x | 4.99x |
| large | 0.0001 | 0.5 | 441.361 | 115.027 | 3.84x | 3.79x |
| far | 0.001 | 0 | 16.270 | 3.819 | 4.26x | 4.23x |
| far | 0.001 | 0.5 | 47.592 | 12.419 | 3.83x | 3.84x |
| far | 0.0001 | 0 | 16.020 | 4.733 | 3.40x | 3.40x |
| far | 0.0001 | 0.5 | 47.247 | 13.992 | 3.36x | 3.33x |

Speedup is the median paired ratio, not the ratio of separate medians. Any slow condition remains in the table. In particular this patch is not a claim of a uniform LD speedup.

### Value-only regression timing

| Case | rtol | LD u | Old/new direct batch ms | Paired speedup | Old/new curve batch ms |
|---|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.824 / 0.816 | 1.02x | 1.065 / 0.952 |
| regular | 0.001 | 0.5 | 0.693 / 0.705 | 1.01x | 0.868 / 0.797 |
| regular | 0.0001 | 0 | 1.034 / 0.988 | 1.05x | 1.311 / 1.082 |
| regular | 0.0001 | 0.5 | 0.988 / 0.959 | 0.98x | 1.117 / 1.080 |
| contact | 0.001 | 0 | 6.960 / 7.293 | 0.92x | 6.811 / 7.115 |
| contact | 0.001 | 0.5 | 7.236 / 7.788 | 0.99x | 8.233 / 7.848 |
| contact | 0.0001 | 0 | 9.530 / 9.383 | 1.02x | 9.233 / 9.059 |
| contact | 0.0001 | 0.5 | 11.541 / 11.247 | 1.03x | 11.338 / 10.891 |
| large | 0.001 | 0 | 9.514 / 9.283 | 1.01x | 9.397 / 9.060 |
| large | 0.001 | 0.5 | 12.002 / 13.093 | 0.92x | 12.478 / 12.225 |
| large | 0.0001 | 0 | 15.276 / 15.221 | 1.00x | 15.197 / 14.958 |
| large | 0.0001 | 0.5 | 41.403 / 41.471 | 1.00x | 41.468 / 41.276 |
| far | 0.001 | 0 | 0.417 / 0.428 | 1.02x | 0.615 / 0.577 |
| far | 0.001 | 0.5 | 0.442 / 0.448 | 1.03x | 0.650 / 0.603 |
| far | 0.0001 | 0 | 0.596 / 0.604 | 1.02x | 0.799 / 0.763 |
| far | 0.0001 | 0.5 | 0.632 / 0.638 | 1.05x | 0.861 / 0.789 |

The value numerical algorithm is unchanged. Small public-call timing fluctuations are shown rather than attributed to a new value-kernel speedup.

## Actual gradient premium

`profile.py after`: nine untimed queries per mode, then 16 identical-input value/gradient pairs at eight nearby positions. Order reverses every pair. These times include Python output/frame overhead. Same absolute tolerance zero and relative tolerance for values and every canonical derivative. The ratio includes any extra quadrature necessary for derivative convergence, not just arithmetic on a fixed value grid.

| Case | rtol | LD u | Value ms/point | Value+gradient ms/point | Added cost | 1.3x goal |
|---|---:|---:|---:|---:|---:|---|
| regular | 0.001 | 0 | 0.1469 | 3.156 | 2048% (21.5x total) | unmet |
| regular | 0.001 | 0.5 | 0.1638 | 8.996 | 5393% (54.9x total) | unmet |
| regular | 0.0001 | 0 | 0.1909 | 3.544 | 1756% (18.6x total) | unmet |
| regular | 0.0001 | 0.5 | 0.2204 | 8.991 | 3979% (40.8x total) | unmet |
| contact | 0.001 | 0 | 1.0144 | 4.368 | 331% (4.3x total) | unmet |
| contact | 0.001 | 0.5 | 1.1801 | 23.049 | 1853% (19.5x total) | unmet |
| contact | 0.0001 | 0 | 1.1601 | 4.901 | 322% (4.2x total) | unmet |
| contact | 0.0001 | 0.5 | 1.6670 | 35.792 | 2047% (21.5x total) | unmet |
| large | 0.001 | 0 | 1.2760 | 5.168 | 305% (4.1x total) | unmet |
| large | 0.001 | 0.5 | 1.5967 | 116.366 | 7188% (72.9x total) | unmet |
| large | 0.0001 | 0 | 1.5752 | 5.786 | 267% (3.7x total) | unmet |
| large | 0.0001 | 0.5 | 2.8466 | 200.160 | 6932% (70.3x total) | unmet |
| far | 0.001 | 0 | 0.1149 | 3.860 | 3258% (33.6x total) | unmet |
| far | 0.001 | 0.5 | 0.1215 | 12.284 | 10013% (101.1x total) | unmet |
| far | 0.0001 | 0 | 0.1541 | 4.826 | 3033% (31.3x total) | unmet |
| far | 0.0001 | 0.5 | 0.1700 | 13.974 | 8120% (82.2x total) | unmet |

## Internal diagnostic timing

The stage harness separates support preparation from integration. Event-centre refinement is inside the integration timer; its cost must not be confused with support discovery. The integral also includes boundary tracking, moving endpoint derivatives, LD samples and adaptive work. Stage counts diagnose work; quad sample counts are not CPU percentages. Three post-first-call observations per condition.

| Case | rtol | LD u | Gradient support ms | Gradient integral ms | Value/gradient refinements | Gradient LD samples / quad samples |
|---|---:|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.047 | 3.172 | 0 / 11 | 0 / 0 |
| regular | 0.001 | 0.5 | 0.048 | 8.978 | 0 / 16 | 868 / 511 |
| regular | 0.0001 | 0 | 0.048 | 3.543 | 2 / 12 | 0 / 0 |
| regular | 0.0001 | 0.5 | 0.050 | 8.972 | 2 / 16 | 868 / 511 |
| contact | 0.001 | 0 | 0.288 | 3.830 | 15 / 15 | 0 / 0 |
| contact | 0.001 | 0.5 | 0.281 | 23.393 | 20 / 43 | 10544 / 1450 |
| contact | 0.0001 | 0 | 0.326 | 4.941 | 18 / 22 | 0 / 0 |
| contact | 0.0001 | 0.5 | 0.292 | 39.941 | 27 / 52 | 22581 / 2506 |
| large | 0.001 | 0 | 0.240 | 4.661 | 17 / 24 | 0 / 0 |
| large | 0.001 | 0.5 | 0.300 | 157.632 | 27 / 65 | 111286 / 10978 |
| large | 0.0001 | 0 | 0.236 | 5.121 | 21 / 34 | 0 / 0 |
| large | 0.0001 | 0.5 | 0.323 | 152.371 | 42 / 74 | 158438 / 12714 |
| far | 0.001 | 0 | 0.030 | 2.730 | 0 / 10 | 0 / 0 |
| far | 0.001 | 0.5 | 0.027 | 8.373 | 0 / 15 | 756 / 756 |
| far | 0.0001 | 0 | 0.044 | 4.351 | 0 / 12 | 0 / 0 |
| far | 0.0001 | 0.5 | 0.034 | 10.649 | 0 / 16 | 868 / 868 |

## Verification

- 21 CTest cases pass, including unit_core and the public API. New tests independently finite-difference a moving panel and its Jacobian in all eight parameters at two step sizes. Rational quad angular endpoints are compared with the original trigonometric quad refinement.
- 64 nearby-source gradient calls pass baseline comparisons: completed support, convergence, and gradient/flux differences within combined reported error estimates (plus roundoff padding). This is regression evidence, not an independent correctness oracle.
- 144 independent finite differences: eight canonical parameters, two step sizes, four source cases, uniform/LD, plus the expanded-matrix large/LD regression point. Flux references use no analytic parameter derivatives, full support with quad-refined event centres, atol=1e-10, rtol=1e-9, and an explicit 512-refinement budget. Gradient calls use atol=1e-8, rtol=1e-6.
- 40 further public parameter finite differences pass in VBM and lcbinint conventions. FD acceptance is the preexisting audit rule abs(delta) <= 1e-4 + 2e-4*abs(FD); the timing tolerances are not substituted for this independent audit.
- All timed results retain convergence checks. Point API value calls report zero parameter-derivative evaluations. No VBM timing/accuracy comparison is added in this phase; prior Singlepoly/Multipoly/Nopoly evidence remains separate.

## Remaining work

The 30% target requires a further algorithm change. LD still promotes complete small/close-root arcs and evaluates many samples in software quad. Reusing support and removing polynomial reconstruction does not remove that cost. The proposed factorized sextic LD kernel and shared fixed/material derivative samples are detailed in `NEXT_ALGORITHM.md`; that kernel is not implemented or validated here.

Binary served as the material-coordinate/error-controller reference. Its default derivative contract is separate (grad_atol=1e-6 and grad_rtol=1e-3), while these timing tests deliberately keep absolute tolerance zero and the same requested rtol for all eight triple derivatives. No speed claim is obtained by switching contracts. Relative-only rho derivatives of small finite-source corrections can demand substantially more accuracy than the flux.

`incremental.diff` contains this phase only; `source.diff` is the full scoped working-tree diff against b4fc6779 and also includes preceding pending edits. Input fixtures are the already committed `triple_resultant_degree_reduction/conditions` and their preserved reference chains. Baseline binaries, intermediate stages and build products stay local. Sources, commands, raw JSON/logs and hashes identify the result. Tests support the exercised matrix, not universal gradient certification or fit readiness.
