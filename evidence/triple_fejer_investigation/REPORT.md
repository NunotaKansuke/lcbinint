# Fejer versus Patterson investigation

Source HEAD: 32b43c1824ab27684688e5d866ce416f9eef4f7f. Production source unchanged; pre-existing ten tracked dirty paths preserved.

## Matched timing
48 naturally routed finite-source integration conditions from triple_post_cleanup_performance/results.json. Same canonical inputs, double precision with existing guarded fallback, atol=0, rtol=1e-3/1e-4, CPU0; per-condition separate state; support preparation and integration included, setup excluded. Four warmups and sixteen rotated/reversed thread-CPU samples. No simultaneous builds/checks. Raw timings, hashes and outputs: comparison.json. This run does not remeasure VBM.

Scalar and Patterson are current production routes. Mixed Fejer explicitly selects the existing confluent Hermite spatial/parameter transport. These routes differ in transported arithmetic as well as quadrature nodes, so their ratio does not isolate the formula alone.

| limb | rtol | scalar ms | Patterson gradient ms | mixed Fejer gradient ms | median per-point Fejer/Patterson |
|---|---|---|---|---|---|
| 0 | 0.001 | 0.7035 | 1.0129 | 1.4200 | 1.143 |
| 0 | 0.0001 | 0.8720 | 1.3393 | 1.6040 | 1.191 |
| 0.5 | 0.001 | 1.0156 | 1.9735 | 6.1448 | 4.078 |
| 0.5 | 0.0001 | 1.1615 | 2.0190 | 6.8205 | 4.701 |

All three routes converged in all 48 conditions; both gradient routes returned finite/valid gradients. Finite/valid is not accuracy certification. Existing mixed Fejer independently passed 240/240 saved canonical FD components (mixed-independent.json), using unchanged offline absolute+relative comparison budgets and reference uncertainty.

## First-order Fejer exploratory trials
fejer-first-order.so swaps integration nodes and embedded estimator, but retains Patterson geometry discovery/identity rules. It passed only 224/240 FD components. This partial replacement is not an equivalent consistent Fejer implementation.
fejer-aligned.so also replaces remaining Patterson discovery, identity and witness rules. It passed only 202/240 components; the largest normalized discrepancy was 1317.4. The cause is unresolved: replacing nodes changes geometry representation, witnesses and value-based acceptance as well as integration. These failures do not establish an intrinsic defect in Fejer quadrature. Neither trial is eligible for adoption or an accuracy-qualified speed claim. Their raw timings are retained in comparison.json for provenance only.

No runtime derivative error estimation or derivative-driven mesh refinement was introduced. Offline FD validation is separate from the runtime value tolerance contract.

## Mathematical and implementation findings
Both current triple routes already transport moving center/width and chart motion. Binary gradients are not exclusively Fejer: tangent/adaptive_epoch.hpp calls fused_gradient::gaussian_replay when tangent_replay is enabled.
Patterson has degree 5 with 3 nodes and degree 11 with 7; ordinary Fejer-II has degree 3 and 7 respectively. fejer-moments.json directly verifies that 3-node Fejer misses the fourth moment by -1/15. Under a one-sided fold map R=Re+w*t^2, the leading mapped uniform/linear-LD terms can have degrees 4/5 (historical fold-mapped tests in triple_coupled_optimization/PROGRESS.md). Patterson can therefore resolve these leading terms at 3 nodes where ordinary Fejer cannot. This is a local explanation, not a universal optimality proof. Existing Fejer confluent Hermite transport uses extra derivative information, so ordinary-node degree alone does not characterize that route.

Decision: retain production dispatcher. A useful future controlled experiment must separate first-order transport, geometry interpolation and quadrature acceptance; node substitution alone has not demonstrated a valid faster route. No general impossibility claim is supported.
