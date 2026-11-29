# Triple algebraic contact optimization

Scope: direct point integration, relative tolerance 1e-3/1e-4, absolute tolerance zero, uniform and linear limb coefficient 0.5. Canonical checkout is experiments/algebraic_boundary, branch experiment/algebraic_boundary, baseline HEAD 50d5073e138329ea36beb5fcace504605096684a with the existing uncommitted triple implementation. Previous final67 is the implementation baseline, not historical D14. No production backend default change.

## Retained changes

- Radial event search favors radial subdivision by a factor of four in its existing normalized coordinates. This resolves thin annular image bands before oversubdividing angle. Domain bounds, exhaustive coverage, Krawczyk tests, budgets, and precision targets are unchanged.
- Angular splits use the cheaper midpoint enclosure except when the split would place t=0 on a child edge; that split retains 7/16. Specialized positive dyadic interval interpolation avoids general sign dispatch.
- The physical stationary exclusion uses the exact identity g_theta = i(g + source - U), U=sum m*conj(l)/conj(z-l)^2. Consequently Re(conj(g)*g_theta)=Re(conj(g)*i(source-U)). The primary at l=0 cancels exactly. Pole and full-lens-map bounds remain in force; this is not a small-mass approximation.
- Retained tensors, certified coverage regions, siblings, and local double/quad refinement are reused. No parameter derivative computation was added to values. No source flux/result cache was introduced.

Rejected trials: putting Bernstein hull tests before physical exclusion, excessive angular bias, Newton centering before region expansion, and replacing complex hypot in the physical screen. Earlier h splitting improved one large-source LD condition but worsened another; integrator.hpp was restored byte for byte. Candidate68/69/70 logs are retained; only candidate69 is the final implementation.

## Paired point measurements

paired.py alternates baseline/current execution order by case, pins CPU 0, uses one thread, times only the native call, and excludes each process's first call. Each timing is the median of four subsequent calls. Both binaries rebuild flux and source support each call; reusable lens geometry is warm. Geometry transformation, Python dispatch and VBM SetLensGeometry are outside timings. These are warm geometry timings, not cold end-to-end costs. Shared host timing variability remains.

16 source points: four existing contact/large/rotated/collinear fixtures plus 12 new near-grazing points. Grazing points come from six smooth critical-curve locations, displacing the source center along the caustic normal by rho*(1 +/- 0.001), with rho=0.03. These are close approaches on both sides, not a certification of exactly degenerate tangency.

64 conditions (16 points x 2 tolerances x 2 profiles), all converged. Median baseline/current speed ratio **1.550**, range **0.910–2.215**. Three conditions were slower, up to about 10%; no exclusions. Raw outputs, exact inputs, binary hashes and errors are in paired.json; rows are in summary.csv.

Selected paired times, milliseconds:

| Point | rtol | Profile | Before | After |
|---|---:|---|---:|---:|
| contact | 1e-3 | uniform | 5.601 | 3.023 |
| contact | 1e-4 | uniform | 4.750 | 2.896 |
| contact | 1e-3 | LD 0.5 | 5.296 | 4.039 |
| contact | 1e-4 | LD 0.5 | 6.628 | 3.953 |
| large | 1e-4 | LD 0.5 | 19.733 | 16.235 |

The separate matched nine-fixture VBM matrix is ../triple_relative_optimization_20261024/contact69/. Its warm contact LD times are algebraic 4.128 / VBM 11.464 ms at 1e-3, and 3.566 / 46.525 ms at 1e-4. Uniform contact remains 2.819 / 0.418 and 2.803 / 0.762 ms respectively: parity is not achieved. Large-source LD still spends most time in flux quadrature, so support optimization alone has limited benefit there. VBM is a comparison, not the correctness authority.

## Validation and limits

- Debug header suite 14/14; full native suite 17/17. Logs tests-debug.log and tests-native.log.
- Surface tests cover both 1/2 and 7/16 interpolation against quad endpoint evaluation across 2,000 random tensors including subnormals/cancellation. Physical exclusion tests retain certified events and enlarged neighborhoods.
- 96 randomized geometries/sources, including low-mass companions: baseline and final exhaustive planners all complete; every event matches within 1.12e-15 in radius plus circular angle. Total search boxes 64,056 -> 43,090. This tests different subdivisions of shared proof machinery, not an independent image-coverage algorithm.
- 32 strict full-support references (rtol 1e-8, atol 0, maximum_refinements 1024), all converged. All 64 optimized values satisfy requested tolerance and reported error plus reference error. Maximum measured relative difference 9.157e-5. Strict references share angular/root machinery and are not an independent integrator.
- Public API 36-condition audit passes; value parameter-DP counts remain zero. Event budget 1 still refuses with event_box_budget.
- Public analytic derivatives pass 10 parameters x 2 finite-difference steps x 2 coordinate conventions. Value and gradient routing remain separate.

This is a measured contact optimization, not completion of the uniform-source VBM parity target. Exactly degenerate tangencies and broad production certification remain outside this bounded validation. The next structural costs are complete event discovery and high-curvature radial/LD quadrature; additional seeds or sampled caustic polylines alone cannot replace coverage proofs.

Comparison audit: see `../vbm_point_comparison_audit_20261024/REPORT.md` for method-separated, matched native timing, per-source strict-reference accuracy checks, and uniform/LD interleaving controls. Small historical uniform/LD timing reversals should not be interpreted from three-call measurements.
