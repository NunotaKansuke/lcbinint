# Triple gradient and light-curve API profile

Baseline: `b4fc6779`. Final patch: `source.diff`; source/extension identities: `provenance.json`. No default backend or requested tolerance changes. All task work stays in the existing checkout.

## Changes

- The native light-curve value adapter now uses the already validated `PreparedRegularSupport` route for rtol >= 1e-4, matching the direct point API. Lens-only preparation and seed proposals survive across epochs; completeness is proved for each current source. Strict requests keep the full planner and exact-epoch cache. A refused prepared plan uses the existing full fallback. No flux or old-source completeness is cached.
- The gradient integrator no longer forcibly disables certified fast angular roots. An explicit `fast_roots=false` option is still respected. Root count, inclusion and topology gates remain; gradient endpoint motion and its quad repairs remain separate.
- Gradient continuation can use the same immutable coefficient/sign cache as values. This cache contains physical polynomial data, not parameter derivatives. Value-only arithmetic/derivative dispatch is unchanged.

## Controlled API timings

`paired.py`: native builds in separate verified Python processes, CPU0, one active numerical worker, READY barrier after import, per-condition warmup outside timers, alternating engine and API order. Absolute tolerance zero; relative tolerance 1e-3 or 1e-4; same source/lens/profile and numerical precision. Object construction is outside timers. Direct timing includes Python calls/frame conversion; curve timing includes coordinate conversion, epoch loop and diagnostic output. Each timed direct call evaluates exactly the same physical positions as the corresponding curve call. These are short, warm, finite-source batches, not a long-trajectory or cold-start claim.

Value-only table uses 32 paired batches from `paired-values.json`; each batch has eight distinct epochs. Gradient table uses six paired batches from `paired.json`; four distinct epochs. Speedup is the median paired old/new ratio and need not equal the ratio of separate timing medians.

### Value-only, eight epochs

| Case | rtol | LD u | Direct old/new ms | Curve old/new ms | Curve speedup |
|---|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.647 / 0.682 | 6.464 / 0.771 | 8.79x |
| regular | 0.001 | 0.5 | 0.706 / 0.730 | 7.161 / 0.842 | 8.76x |
| regular | 0.0001 | 0 | 0.798 / 0.846 | 6.794 / 0.920 | 7.30x |
| regular | 0.0001 | 0.5 | 0.879 / 0.976 | 10.557 / 1.076 | 9.09x |
| contact | 0.001 | 0 | 5.595 / 6.424 | 13.770 / 6.850 | 2.12x |
| contact | 0.001 | 0.5 | 6.977 / 8.327 | 16.376 / 8.050 | 2.11x |
| contact | 0.0001 | 0 | 6.871 / 7.962 | 15.893 / 8.093 | 1.94x |
| contact | 0.0001 | 0.5 | 8.669 / 9.098 | 19.097 / 9.377 | 2.05x |
| large | 0.001 | 0 | 6.623 / 7.846 | 26.580 / 7.656 | 3.30x |
| large | 0.001 | 0.5 | 10.386 / 11.127 | 33.604 / 11.393 | 2.86x |
| large | 0.0001 | 0 | 11.569 / 12.229 | 30.243 / 12.571 | 2.36x |
| large | 0.0001 | 0.5 | 29.624 / 30.566 | 57.878 / 31.697 | 1.85x |
| far | 0.001 | 0 | 0.316 / 0.338 | 5.055 / 0.449 | 11.06x |
| far | 0.001 | 0.5 | 0.324 / 0.353 | 4.960 / 0.446 | 11.29x |
| far | 0.0001 | 0 | 0.568 / 0.595 | 6.428 / 0.742 | 8.60x |
| far | 0.0001 | 0.5 | 0.556 / 0.521 | 5.695 / 0.618 | 8.77x |

The direct value algorithm was not changed; its measured fluctuations are shown rather than interpreted as a new value-integrator speedup.

### Values plus all derivatives, four epochs

| Case | rtol | LD u | Direct old/new ms | Direct speedup | Curve old/new ms | Curve speedup |
|---|---:|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 138.190 / 50.890 | 2.76x | 138.746 / 51.496 | 2.68x |
| regular | 0.001 | 0.5 | 188.014 / 98.418 | 1.90x | 195.389 / 96.664 | 2.03x |
| regular | 0.0001 | 0 | 147.753 / 54.247 | 2.74x | 146.041 / 52.163 | 2.80x |
| regular | 0.0001 | 0.5 | 210.863 / 108.605 | 1.95x | 209.795 / 110.607 | 1.85x |
| contact | 0.001 | 0 | 378.114 / 95.935 | 3.96x | 382.953 / 99.330 | 3.92x |
| contact | 0.001 | 0.5 | 341.279 / 142.754 | 2.28x | 322.863 / 145.058 | 2.21x |
| contact | 0.0001 | 0 | 399.076 / 99.247 | 4.14x | 402.840 / 101.031 | 3.96x |
| contact | 0.0001 | 0.5 | 513.957 / 232.137 | 2.25x | 508.463 / 223.446 | 2.24x |
| large | 0.001 | 0 | 642.133 / 128.619 | 5.00x | 640.559 / 124.708 | 5.11x |
| large | 0.001 | 0.5 | 1914.299 / 1203.271 | 1.61x | 1918.309 / 1181.992 | 1.60x |
| large | 0.0001 | 0 | 741.177 / 144.590 | 5.12x | 748.874 / 140.346 | 5.39x |
| large | 0.0001 | 0.5 | 2177.035 / 1369.549 | 1.64x | 2165.070 / 1353.881 | 1.61x |
| far | 0.001 | 0 | 113.146 / 44.837 | 2.50x | 112.419 / 45.189 | 2.47x |
| far | 0.001 | 0.5 | 232.007 / 139.366 | 1.64x | 236.035 / 147.008 | 1.61x |
| far | 0.0001 | 0 | 126.169 / 49.266 | 2.52x | 126.096 / 50.312 | 2.51x |
| far | 0.0001 | 0.5 | 266.334 / 152.536 | 1.75x | 249.921 / 153.535 | 1.62x |

## Gradient overhead at identical source positions

`profile.py after` compares value-only and gradient calls at identical four nearby positions, reversing order on alternate calls. The first call per mode is excluded; medians below use three measurements per mode. This is a diagnostic of the very large overhead, not a tightly sampled universal overhead estimate. Gradient convergence also requires its own eight canonical derivative error estimates to satisfy the requested tolerances. Thus the ratio includes extra quadrature and topology precision; it is not the cost of differentiating a fixed value grid.

| Case | rtol | LD u | Value ms/point | Gradient ms/point | Increase |
|---|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.1175 | 13.502 | 11396% (115.0x) |
| regular | 0.001 | 0.5 | 0.1392 | 22.340 | 15947% (160.5x) |
| regular | 0.0001 | 0 | 0.1372 | 12.106 | 8722% (88.2x) |
| regular | 0.0001 | 0.5 | 0.1639 | 24.724 | 14983% (150.8x) |
| contact | 0.001 | 0 | 0.9283 | 16.696 | 1699% (18.0x) |
| contact | 0.001 | 0.5 | 0.8246 | 38.187 | 4531% (46.3x) |
| contact | 0.0001 | 0 | 0.8078 | 20.613 | 2452% (25.5x) |
| contact | 0.0001 | 0.5 | 1.4812 | 60.190 | 3964% (40.6x) |
| large | 0.001 | 0 | 0.9485 | 23.784 | 2407% (25.1x) |
| large | 0.001 | 0.5 | 1.5190 | 200.939 | 13128% (132.3x) |
| large | 0.0001 | 0 | 1.0149 | 23.781 | 2243% (23.4x) |
| large | 0.0001 | 0.5 | 1.8518 | 225.829 | 12095% (122.0x) |
| far | 0.001 | 0 | 0.0754 | 11.035 | 14530% (146.3x) |
| far | 0.001 | 0.5 | 0.0939 | 34.635 | 36775% (368.8x) |
| far | 0.0001 | 0 | 0.0939 | 15.130 | 16019% (161.2x) |
| far | 0.0001 | 0.5 | 0.1071 | 34.186 | 31810% (319.1x) |

## Internal cost and remaining work

Stage timers exclude frame conversion, Python and I/O. Three post-first-call measurements per condition. The support timer is full support for gradients and prepared support for values; the integral timer includes angular root tracking, moving endpoints, value/derivative accumulation and adaptive refinement. These are fused operations: subtraction of value time does not independently identify pure derivative arithmetic.

| Case | rtol | LD u | Gradient support ms | Gradient integral ms | Value/gradient refinements | LD samples / quad samples |
|---|---:|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.637 | 13.157 | 0 / 10 | 0 / 0 |
| regular | 0.001 | 0.5 | 0.828 | 29.667 | 0 / 10 | 2790 / 1620 |
| regular | 0.0001 | 0 | 0.806 | 15.372 | 2 / 10 | 0 / 0 |
| regular | 0.0001 | 0.5 | 0.805 | 27.892 | 2 / 10 | 2790 / 1620 |
| contact | 0.001 | 0 | 1.057 | 16.235 | 15 / 16 | 0 / 0 |
| contact | 0.001 | 0.5 | 1.460 | 43.827 | 20 / 23 | 20974 / 2299 |
| contact | 0.0001 | 0 | 1.348 | 23.197 | 18 / 22 | 0 / 0 |
| contact | 0.0001 | 0.5 | 1.272 | 64.704 | 27 / 28 | 39364 / 4673 |
| large | 0.001 | 0 | 1.384 | 24.297 | 17 / 25 | 0 / 0 |
| large | 0.001 | 0.5 | 1.294 | 229.284 | 27 / 49 | 137082 / 19932 |
| large | 0.0001 | 0 | 1.453 | 29.666 | 21 / 34 | 0 / 0 |
| large | 0.0001 | 0.5 | 1.354 | 270.428 | 42 / 53 | 169897 / 24044 |
| far | 0.001 | 0 | 0.627 | 12.712 | 0 / 8 | 0 / 0 |
| far | 0.001 | 0.5 | 0.646 | 38.601 | 0 / 10 | 3348 / 3348 |
| far | 0.0001 | 0 | 0.666 | 13.274 | 0 / 8 | 0 / 0 |
| far | 0.0001 | 0.5 | 0.700 | 42.396 | 0 / 10 | 3348 / 3348 |

Support is only a small share of the remaining gradient time. Disabling the old forced slow-root route alone reduced the regular uniform integral from about 45 ms to 14 ms in the isolated stage experiment (`stages-before.json`, `stages-fast-roots.json`). This is evidence for the boundary-search cost, not a complete time attribution. The LD sample/quad counts identify further candidates but are not sampled CPU-time percentages. Uniform has no LD sample evaluations: zero here does not mean zero derivative work at moving endpoints.

Next priority: profile moving angular endpoints and the gradient-driven radial controller, then reduce avoidable LD quad work with a roundoff/error gate. Preserve derivative tolerances and retain accepted quadrature work. The current gradient premium is still tens to hundreds of times the value cost in these fixtures; small value-only micro-optimizations are a lower priority. Light-curve values now approach the sum of direct point calls for these short batches; full trajectories, changing lens parameters, and cold startup are not characterized by this timing matrix.

## Numerical verification

- 20 related CTest tests pass, including public API, invariances, explicit event-budget failure and new moving/repeated-epoch U/LD checks at both loose tolerances.
- 128 same-input comparisons with the baseline pass for convergence, flux differences bounded by combined reported errors, and canonical gradient differences bounded by combined reported errors. This checks regression, not independent correctness.
- 48 finite differences: source x/y/rho, two step sizes, four cases, uniform and LD; plus 40 public parameter finite differences in both coordinate conventions. Acceptance remains the preexisting audit rule abs(diff) <= 1e-4 + 2e-4*abs(FD).
- The initial strict value-only reference at rtol=1e-9 exhausted its default refinement budget for contact U. The incomplete results/log are preserved as `finite-difference-incomplete.*`. The final FD harness keeps rtol=1e-9, refines only event centres in quad (an existing operation), and uses an explicit 512-refinement reference budget. It uses the value integral, not its analytic parameter derivatives. This is a reference-harness repair, not a change to production tolerances or a claim that all strict native calls converge.
- Paired API batches require every engine call to converge and require old/new flux agreement within twice the requested relative tolerance. This comparison alone cannot establish which result is correct. No new comparison against VBM is claimed here; the earlier Singlepoly/Multipoly/Nopoly evidence remains separate.

The tests support adoption on the exercised matrix; gradient precision across all lens geometries and fit readiness are not certified.
