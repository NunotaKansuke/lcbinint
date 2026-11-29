# Shared workspace cost reduction and Fejer follow-up

Source base32b43c1824ab27684688e5d866ce416f9eef4f7f, experiment/algebraic_boundary, rogue1. This turn adds radius_terms.hpp and test_promotion.cpp changes only. Prior uncommitted first-order Fejer work and ten unrelated tracked dirty paths are preserved. No commit/push.

## Adopted change
RadiusWorkspace allocates angular samples and local promoted-precision endpoint arrays only when needed. Topology-only workspaces, including gradient-frontier geometric preparation, avoid these allocations. Uniform value-only radii return the exact already-proved angular width integral without traversing angular quadrature levels or preparing unused LD constants. Fresh objects avoid duplicate blanket initialization; reinitialization still clears previous state, including configuration made before the first initialize call. Configuration setters mark that state explicitly; counters reset on initialize.

These are shared workspace changes with the main measured benefit in value-only calls. No derivative-specific computations were added to values, no quadrature acceptance/error/tolerance was relaxed, no new precision fallback was introduced, and default Patterson/Fejer routing is unchanged. The first-order Fejer reference still retains its conservative minimum stage5.

## Final verification
- Final Release native build with maximum two compiler processes; full CTest30/30: final-native-build.log, ctest.log.
- Added lifetime regressions: early endpoint promotion, switching U/LD and geometries, failed-initialize retry, and pre-initialize derivative settings versus fresh workspace. Existing sample retention and independent physical tests remain active.
- Native C ABI rebuilt after the final native libraries: final-native.so, final-native-cabi-build.log.
- Three routes x48conditions =144 bitwise-identical numerical outputs, error estimates, flags and work counters versus the previous working snapshot, excluding clock diagnostics: native-parity.json.
- Independent canonical FD240/240 and physical-coordinate88/88; saved comparator matrices120/120 and86/86: native-independent.json, native-physical.json, native-broad.json, native-saved.json. Offline criteria and uncertainty budgets unchanged. Saved comparators are not independent truth by themselves.

## Matched final timing
Same48 naturally routed integration conditions as the preceding benchmark: twelve disks, one triple lens geometry, U/LD0.5, rtol1e-3/1e-4, atol0. CPU0, separate DSO namespaces and separate states per route/condition, six warmups and24 rotated/reversed thread-CPU samples. Includes support preparation+integration, excludes state/library setup. No simultaneous builds or validation. Raw timings and outputs: final-comparison.json; summary: final-summary.json. Hardware frequency/background load is uncontrolled. VBM was not rerun; no new VBM comparison is claimed.

Times below are medians across12 per-point medians in ms. Savings are medians of the twelve paired time ratios, so they are not obtained by dividing aggregate time medians. Sub-percent gradient changes are not treated as a robust practical speedup.

| limb | rtol | value after ms | paired value savings | Patterson gradient after ms | paired savings | Fejer gradient after ms | paired savings |
|---|---|---|---|---|---|---|---|
| 0 | 0.001 | 0.673 | 2.00% | 1.042 | 0.42% | 1.416 | 0.55% |
| 0 | 0.0001 | 0.807 | 3.03% | 1.087 | 0.33% | 1.391 | 0.45% |
| 0.5 | 0.001 | 1.007 | 1.53% | 1.860 | -0.12% | 2.514 | 0.38% |
| 0.5 | 0.0001 | 1.003 | 1.20% | 2.132 | 0.07% | 2.379 | 0.34% |

Value-only U improved2.0-3.0%, LD1.2-1.5% in this final run. Gradient differences remain below0.6%. Relative derivative overhead is not solved and can increase as the scalar route improves more. The requested <=30% overhead remains unmet; this report does not claim completion of the Fejer optimization.

## Rejected candidates retained
- Normalize the seven-node boundary-shape identity by image width and apply it to LD too, with lower minimum stage: at most236/240 independent components passed among these runs; rejected.
- One additional retained angular cofactor level after value convergence:238/240 independent,117/120 saved broad comparator,86/86 saved holdout. Did not resolve the disputed components; rejected.
- Lower the minimum stage only on panels without a discovered complex chart: stage3 gives226/240,99/120,65/86; stage4 gives236/240,104/120,78/86. All broad calls converged in value, so these are not merely iteration-budget failures. Rejected without changing criteria.
- Inline small quadrature arrays: numerical checks pass but whole-call changes are around measurement noise; not adopted.
- Exact even/odd radial Fourier-polynomial Horner compression: numerical checks240/120/86/88 pass, but no material whole-call speed gain; not adopted. Fewer polynomial operations alone do not establish whole-integrator improvement.
Individual source snapshots, builds, raw validation failures and timing files are retained under this directory. No successful subset was used to promote an otherwise failing candidate.

## Current binary contact counterexample
Rebuilt binary-current.so from binary-kernel.cpp against the current binary implementation. Two source disks rho0.15/0.3 close to a caustic of q0.25,s1, evaluated for U/LD0.5 and rtol1e-3/1e-4. Same exact external support and physical seeds for values and derivatives; preparation excluded from BOTH. CPU0, four warmups+16 alternating-order thread-CPU samples, with no concurrent compilation/testing: binary-current-timing.json.

These eight conditions give gradient/value time ratios7.85-12.65 and exactly320 additional radial evaluations in every condition:83->403,123->443,107->427,67->387,115->435 as applicable. Scalar and gradient values are bitwise identical in these calls; convergence/support-plan completion/finite-gradient flags pass. Gradients were NOT independently precision-certified at these two particular disks in this timing run. The static binary code contains geometry-triggered fixed Gaussian replay; the exact per-stage attribution of all320 evaluations was not instrumented here.

This is a counterexample to the premise that binary contact gradients always have small added cost. It is not a claim about all binary cases, not an accusation of a numerical bug, and not a triple-versus-binary absolute-time comparison: geometries and timing boundaries differ. Binary's useful first-order transport and caches remain references, but copying its contact replay does not establish <=30% overhead.
