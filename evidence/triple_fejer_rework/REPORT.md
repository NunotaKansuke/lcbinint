# First-order Fejer rework

## Outcome and limits
Implemented an internal first-order Fejer route, sharing the physical value/eight-tangent packet transport with Patterson rather than using the old mixed spatial/parameter Hermite route. Production dispatch remains unchanged. This is a validated comparison baseline, NOT a completed performance optimization and NOT evidence that Fejer is intrinsically slower or faster.

Source base 32b43c1824ab27684688e5d866ce416f9eef4f7f, experiment/algebraic_boundary, rogue1. See source.patch and manifest.json. No commit/push. The ten pre-existing tracked JAX/documentation dirty files were preserved.

## Implementation
- FirstOrderPanel<Gradient,Fejer> owns common physical root continuation, endpoint transport, moving chart Jacobians, LD angular integration, retained packets and value-only error control. PattersonPanel and FejerPanel are aliases.
- Integration, discovery, boundary interpolation/identity weights and positive embedded estimator consistently select the same family. No Python/public gradient-policy selector was added.
- The Fejer route retries complex-fold discovery once after growing an initially empty three-position search to seven positions. An empty initial search was previously treated as final even after new geometry became available. Newly introduced charts retain the physical point/packet cache and rebuild the coarse estimate on the new coordinates.
- This is an observed source of lattice dependence: aligned Fejer with minimum stage5 previously passed226/240 independent components; the otherwise matched rediscovery variant passed240/240. At stage3 the largest prior normalized discrepancy1317 falls to8.17, but low-order failures remain. Thus rediscovery fixes the large missed-chart discrepancy, not all low-order resolution problems.
- Fejer reference currently retains conservative minimum stage5 (stage4 on weighted LD, existing mixed-fold handling unchanged). With local cell scheduling this is NOT a claim that every cell uses31 points. This floor is a temporary comparison baseline, not a mathematical optimum. It increases refinement work and must not be called a successful speed optimization.
- No runtime derivative error estimate, derivative tolerance or derivative-based refinement was introduced. No source-disc shortcut was added. Default values and gradients still use their separate existing frontiers.

## Binary reference
Inspected tangent/fused_k.hpp (shared E/O Jacobian across RHS; nested angular value+tangent accumulation), tangent/seeded_radial_frontier.hpp, tangent/adaptive_epoch.hpp and tangent/fused_gaussian.hpp. Binary is not uniformly Fejer: its tangent route includes fixed Gaussian replay. Its cheap transport and quadrature choices must be considered separately. This change implements the shared first-order packet principle; it does not claim a complete port of all binary optimizations.

## Validation
- Native Release build, at most two compiler processes: native-full-build.log.
- Full rebuilt CTest30/30, including32 additional fixed-band Fejer scalar FD comparisons, packet retention checks, and a two-step independent scalar FD regression for the missed complex fold: ctest.log and tests/triple_algebraic/test_first_order.cpp.
- Independent canonical FD240/240 with unchanged reference uncertainty/budgets: native-independent.json.
- Physical-coordinate independent references88/88, max error/budget0.08191: native-physical.json.
- Saved comparison matrices120/120 and86/86: native-broad.json, native-saved.json. These saved gradient comparators alone are not independent correctness oracles.
- Default scalar/gradient parity96/96 bitwise identical for numerical outputs, flags and work counts, excluding wall-clock diagnostics: default-parity.json. New Fejer is mode2 only in native-kernel.cpp; mode0/1 retain defaults.
- Rejected tuning/discovery/controller trials remain in trial-summary.json and individual raw artifacts. Several240-component successes failed the broader matrices; they were not adopted. No thresholds were relaxed.

## Matched performance
Same48 naturally routed finite-source integration conditions as triple_post_cleanup_performance/results.json: twelve disks, U/LD0.5, rtol1e-3/1e-4, atol0. CPU0, isolated DSO namespaces, fresh separate state per engine/condition, four warmups and sixteen rotated/reversed thread-CPU samples. Support preparation+integration included, state/library setup excluded. No simultaneous compilation or validation. VBM was not rerun in this focused experiment.

Times are medians across12 per-condition medians (ms). Last column is median of per-condition ratios and is not the ratio of table medians.

| limb | rtol | scalar | current Patterson gradient | old mixed Fejer gradient | new first-order Fejer gradient | new Fejer/Patterson |
|---|---|---|---|---|---|---|
| 0 | 0.001 | 0.811 | 1.289 | 1.600 | 1.762 | 1.339 |
| 0 | 0.0001 | 0.952 | 1.409 | 1.640 | 1.772 | 1.267 |
| 0.5 | 0.001 | 1.147 | 2.165 | 6.669 | 2.721 | 1.388 |
| 0.5 | 0.0001 | 1.248 | 2.324 | 8.588 | 2.775 | 1.223 |

All48 new Fejer calls converged with valid support and finite gradients; accuracy is adjudicated by the independent checks above, not these flags alone. Raw times, hashes and outputs: final-comparison.json. All baseline and candidate timings are from this same run; do not compare absolute times across historical runs as speed changes.

The new Fejer route reduces old mixed-Fejer LD cost by median per-point factors2.77/3.44, but uniform is slower than old mixed Fejer. New Fejer remains22-39% slower than current Patterson. This does not isolate quadrature formula quality: the reference Fejer minimum stage/discovery work is more conservative. For U1e-3, same first-order counters show median derivative evaluations484 ->876 and refinements12 ->27. Support preparation remains approximately0.28-0.29ms. Additional integration work dominates the difference. Scalar and old-mixed counters do not have identical instrumentation semantics; do not compare their raw evaluation counts directly with first-order counters.

## Assessment
The previous mixed-Fejer versus first-order-Patterson comparison confounded arithmetic and quadrature. This rework provides an actual lightweight Fejer implementation and exposes a discovery dependency. It supports the claim that the old Fejer derivative implementation was expensive, particularly for LD. It does NOT establish the stronger prediction that optimized Fejer must beat Patterson, and the requested low derivative overhead remains unmet. Default routing was therefore not switched to a slower baseline. Low-order geometry/representation regularity, rather than merely renaming the quadrature, remains unresolved; broad and independent gates must stay fixed in further work.
