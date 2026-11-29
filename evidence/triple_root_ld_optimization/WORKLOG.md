# Root proof and difficult LD optimization

Scope: preserve requested rtol/atol, root counts and proof acceptance; optimize value/gradient common physical interval arithmetic, then value-only difficult LD. No production-default changes, no D14 route changes.

Baseline: ../triple_uniform_profile/kernel.so copied to kernel-before.so, point-final copied to point-before before edits. Canonical checkout experiment/algebraic_boundary, HEAD 50d5073e; dirty checkout preserved.

Changes under evaluation:
- physical_jet.hpp: real_scale removes identically zero cross products in real-times-complex interval operations. Physical formulas and proof gates retained; independent generic jet expression retained in tests.
- radius_terms.hpp: value-only repair computes high-precision endpoints lazily for an arc that actually requires high-precision sampling. Gradient route retains eager moving-endpoint preparation.
- local_precision.hpp: immutable value-only high-precision fixed-radius ray shares promoted lens/geometry constants and primary radial term. Quad endpoint Newton threshold/iteration policy unchanged. General evaluator and gradient route retained.
- Independent promoted corner tests added for interval value/angular methods, alongside existing all-event-derivative tests; cached quad values/tangents checked against original three-lens evaluator.

All performance runs use CPU0 and one active numerical worker; no compilation concurrent with timing. Paired before/after and all three VBM methods use the preserved point inputs, precision policies, rtol=1e-3/1e-4, atol=0.

Rejected experiment: using the ordinary per-sample budget in repair preserved accuracy but promoted more samples on large LD (e.g. offset point 3, quad 44 -> 100). Its full snapshot/results are in rejected-budget/. Removed the budget change and its additional roundoff ledger; restored incumbent repair precision selection.

Further retained simplifications: chart orientation uses exact unary negation instead of outward-rounded multiplication by +/-1. Repair uses sincosq once and caches the quad pi constant. Quad endpoint Newton stopping logic is shared by original and cached evaluators, with unchanged thresholds. Final timing and validation are rerun after this selection.
