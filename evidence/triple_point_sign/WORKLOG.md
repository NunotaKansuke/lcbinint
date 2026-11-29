# Active point-sign optimization

Canonical checkout experiment/algebraic_boundary, HEAD 50d5073e. Existing dirty work preserved. Baseline copied from ../triple_angular_adaptation/kernel.so and point-final.

Previous turn was progress: adopted LD local angular work allocation and fixed-radius evaluator; full verification passed, artifacts hashed. Current turn also has concrete progress: direct physical error-ball sign evaluator rejected (slower); cached polynomial endpoint sign filter implemented and screened. Double-only helps uniform but costs LD due ambiguous strict signs. Mixed double / hardware-80 coefficient tier passed 324 direct-input checks and screening gave representative contact ~1.07–1.11x before/after. These are screening figures, not final.

Current production changes: new triple/point_polynomial.hpp, angular_topology.hpp adds lazy per-query coefficient caches and endpoint filter, radius_terms.hpp passes cache for value only; tests add test_point_sign.cpp and CMake target. Completeness and physical interval fallback remain intact. Neither tolerance nor flux results are cached/relaxed.

verify-final.sh launched attached under tool session 91110. It starts a full native rebuild then native tests, Debug radius/integrator/point_sign, kernel/point builds, independent matrices and gradients, full VBM methods, paired nearby/contact/cold/stages and matched fresh VBM. Must monitor this exact handle to completion; do not modify active script or source while it builds/benchmarks. Not a detached launch.

Remaining: resolve actual failures, assess final paired performance (especially regular regressions and strict LD), create REPORT.md / source archive / scoped patch / provenance hashes. Then continue toward the overall objective if common uniform cost / 30% aspiration remains unresolved. No commit/push/memory updates authorized.

## Amortization regression found and corrected candidate

The first full run (32-request table threshold) completed all accuracy checks but paired nearby timing found symmetric LD rtol=1e-4 slowdown ~45%, with only 36 radii. Not accepted. All its raw JSON/logs and binaries are preserved in trial-threshold32/ and rows-threshold32/. Raising the threshold to 64 removed the large symmetric regression in a new 36-condition paired nearby screen while preserving representative contact gains (~1.05–1.09x screen). Coefficient caches were then changed to shared immutable pointers so unused caches do not enlarge every query by inline polynomial storage.

Final verification of the 64-request/pointer candidate is now attached under session 58132 (not 91110). Source is frozen while it runs. Current kernel.so/point-final will be rebuilt by that script; do not combine threshold32 outputs with final claims. After session 58132 completes, run cumulative_paired_stream.py and cumulative_paired_contact_stream.py serially (CPU0) to compare against kernel-origin.so from the pre-angular-optimization stage, then finalize.py / SHA checks. The finalizer currently includes phase-only distribution and VBM table; add cumulative distribution and note the rejected threshold32 regression. No goal completion claim yet.

## Final validation completed

Session 58132 completed exit 0 (64-request, shared-pointer version). All 19 native and 3 selected Debug tests passed, including 46270 independent coefficient/sign checks. Direct 324, heldout 72, contact 48, LD extremes 16, public API, both gradient conventions, main/matched VBM runs and paired timing protocols completed. No active build/benchmark remains.

Cumulative nearby and contact protocols completed. The first cumulative contact driver mistakenly invoked ordinary paired_stream.py workers (thus used phase baseline, not origin). Its outputs are preserved as invalid-worker-* and excluded from claims. The corrected driver invokes cumulative_paired_stream.py and the corrected cumulative contact run completed exit 0 under session 59909. Ordinary phase comparisons were not affected.

The objective remains active: representative contact cases improved, but normal cases are essentially unchanged/slightly slower and a universal 30% gain is not established. Potential next work: amortize source-independent lens coefficient construction across the existing PreparedRegularSupport lens identity (m1,m2,a,bx,by), combining source X,Y,rho coefficients per query. This may remove the table construction cost and enable the filter for short regular queries, but requires an explicit geometry-owned cache, no flux-result cache, exact identity and error propagation, and cold/warm timings. Also consider measured failure/cost-driven activation instead of fixed request threshold. Preserve this phase's results before new source changes.
