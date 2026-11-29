# Active lens-only coefficient optimization

Canonical checkout /rogue1_8/nunota/lcbinint/experiments/algebraic_boundary, branch experiment/algebraic_boundary, HEAD 50d5073e. Baseline ../triple_point_sign/kernel.so and point-final. Prior turn was progress: accepted cached endpoint polynomial signs with full tests/hashes, original goal still active.

Current implementation: point_polynomial.hpp adds LensCache<T> source-independent four-table decomposition and LensContext (exact lens identity, atomic count, once-only immutable basis); PreparedRegularSupport owns context and attaches it to completed RadialEventPlan; integrate value path passes it to its private AngularCoefficientCache. Long-double query tables can be combined from geometry basis after 4 completed queries and only after the incumbent 64-request filter threshold. Double remains direct. Parameter gradients skip context acquisition. No flux-result cache/tolerance relaxation.

Measured/rejected: early activation at 4 continuation requests slows normal cases; factored double coefficients widen enclosures and slow uniform cases. Rejected versions preserved. Current screened warm nearby contact LD ~1.07x (1e-4) / 1.10x (1e-3), uniform ~unchanged. Normal remains unchanged or slightly slower. These are screens, not final timings.

Final verification is attached to tool session 87741; native 20 and selected Debug 3 have passed, kernel/point builds and remaining numerical/benchmark pipeline progressing. Do not modify active script/source or start another numerical worker while it runs. Not a durable detached job. All earlier tool sessions completed.

Remaining: monitor exact handle 87741, fix real failures, assess final paired/cold and matched VBM including normal regressions, generate report/scoped patch/source archive/provenance/hashes. Preserve dirty root CMake changes; root-cmake-before.txt is the snapshot before our Threads dependency additions. Do not commit/push or update memory.

## Final pipeline state

Session 87741 completed exit 0: native 20/20 and selected Debug 3/3, public accuracy/heldout/contact/LD/gradient matrices, before/after and VBM protocols all passed. Cumulative origin comparisons then completed exit 0 under session 74633. No active build or numerical worker remains. Current warm nearby contact LD paired speedup is ~1.11x at 1e-3 and ~1.076x at 1e-4; uniform roughly unchanged. Cold cohort median ~0.997x, as expected from retaining the direct construction path. Full finalizer/report/hash production remains (finalize.py now written).

The goal remains active: normal uniform cost / universal ~30% improvement is unresolved. Do not reinterpret the coefficient micro speedup as whole-query speedup. Next step should profile the remaining common cost before adding more algebra: distinguish seed/support proof, Newton proposals, endpoint interval proofs, polynomial formation/evaluation, angular samples, and quadrature error control. A direct physical error-ball evaluator was already rejected in triple_point_sign (1.5x slower), so do not repeat it. A cheaper analytically derived roundoff sign filter at represented points might help coarse uniform endpoints, but the existing sample roundoff estimator alone is NOT a valid sign certificate. Any such filter needs a documented bound and independent interval/quad tests, retaining the incumbent proof on ambiguity. Geometry cache cannot profitably force the full sextic filter onto short isolated two-root components in the tried forms.

## Post-verification measurements

The coefficient microbenchmark was tightened to consume all direct and combined coefficients via equal volatile checksums (old source/log preserved). Corrected 100-query times: double 0.114 ms combined vs 3.78 ms direct, wide 0.311 ms combined vs 12.96 ms direct. Lens-only initialization 0.180 / 0.478 ms. These are construction/checksum figures, not whole-integral speedups.

Activation sequence benchmark completed exit 0 under session 36934. Query 4 pays ~0.33–0.35 ms extra in representative contact LD, with later calls benefiting; report this rather than hiding initialization behind warmups. The standalone corrected microbench session 41742 also completed. No process remains active. Final report/scoped archive/provenance/hashes now ready to generate. Original objective remains active: normal uniform/overall 30% still unresolved; profiling remaining common work is the next useful action.
