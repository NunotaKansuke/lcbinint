# Triple algebraic point-integrator optimization audit

2026-10-28. Checkout: `experiments/algebraic_boundary`, branch `experiment/algebraic_boundary`. Comparison commit: `2afd056a9fad679380a5a7f1b832732e39558039`. No commit or push was made in this continuation.

## Result

The selected improvements are implemented in the normal scalar/gradient entry points. The <=30% derivative added-cost target is **not achieved**. Do not describe the result as binary-equivalent completion or universal gradient certification.

The committed baseline was reconstructed with `git archive HEAD src` and rebuilt with the same C ABI harness and compiler settings as the selected kernel. Measurements below use that rebuilt baseline, not a historical timing. Both libraries are isolated using `dlmopen`.

## Implemented

- Inline storage for at most six angular brackets and three positive arcs; sorted contiguous radius caches with stable point ownership. These common changes benefit both scalar and derivative calls.
- After common 1/3/7 initialization, refine the worst radial cell and retain every other complete value/tangent contribution. Existing nodes, successful endpoint work and local repairs remain cached.
- Spatial geometry consistency from already polished endpoints: uniform uses three integration-by-parts identities of retained positions/slopes; LD compares coarse predictors against actual endpoint positions. This is not an online parameter-gradient error controller. The geometry threshold is separate from the unchanged requested flux tolerance.
- LD physical differentiation at fixed angular coordinate. The derivative of the full integrand is transformed consistently; physical endpoint terms vanish and internal piece boundaries cancel. Existing experimental cell-transport configurations retain their incumbent formulation.
- Interior angular order 6; physical ends use at least 12 points in the selected first-order transport. Symmetric hyperbolic offsets are shared across equal-width interior cells.

The newly found fixture `(X,Y,rho,m1,m2,a,bx,by)=(.127,.064,.295,.18,.09,1.03,-.42,.61)` fails three independent gradient comparisons in the committed baseline at rtol=1e-3; the selected implementation passes them.

## Accuracy

- CTest: 30/30 passed after the final rebuild, including permanent `test_gradient_contract.cpp`.
- Independent scalar five-point FD: 160 canonical components across five geometries, U/LD=.5, and requested rtol=1e-3/1e-4. Scalar references use rtol=1e-10 and steps 1e-3,5e-4,2.5e-4, with step convergence and propagated value uncertainty retained.
- Another 80 pure-LD components follow the exact physical identity `g(1)=2.5*g(.5)-1.5*g(0)` with propagated reference uncertainty. All 240 pass the unchanged gate `1e-4+2e-4*abs(reference)`, including uncertainty. Committed baseline: 237/240.
- Rebuilt public Python API: 88 physical-coordinate derivative comparisons pass. `gradient_precision_checked` remains false.
- Broad matrix: 120/120; saved cases: 86/86; additional holdout conditions: 24/24.

These are bounded validation results, not a universal error certificate.

## Paired point timings

CPU 0; thread CPU time; support preparation plus integration; 4 warmups + 24 rotated/reversed samples per configuration; two independent paired runs. rtol=1e-3/1e-4, atol=0. No concurrent compilation or validation during release timings. CPU frequency is uncontrolled. Cases naturally require integration near caustics; no hex/source-disc shortcut or light-curve API is timed.

|Case|LD u|rtol|Value ms|Gradient ms|Value time reduction|Gradient time reduction|Derivative added cost|
|---|---:|---:|---:|---:|---:|---:|---:|
|contact|0.0|0.001|0.424–0.430|0.661–0.662|2.2–4.1%|3.2–3.5%|53.8–56.1%|
|contact|0.0|0.0001|0.517–0.517|0.696–0.697|3.5–3.8%|6.9–6.9%|34.7–34.8%|
|contact|0.5|0.001|0.528–0.529|1.075–1.080|2.2–2.7%|1.3–1.7%|103.5–104.2%|
|contact|0.5|0.0001|0.636–0.638|1.174–1.184|2.6–3.2%|4.3–5.3%|84.4–85.5%|
|large_contact|0.0|0.001|0.482–0.482|0.860–0.864|2.7–3.1%|8.5–9.0%|78.4–79.5%|
|large_contact|0.0|0.0001|0.563–0.565|1.032–1.032|2.9–4.5%|5.2–5.4%|82.6–83.4%|
|large_contact|0.5|0.001|0.667–0.674|1.553–1.554|1.3–2.6%|18.3–18.5%|130.4–133.0%|
|large_contact|0.5|0.0001|1.109–1.113|1.987–1.989|2.3–2.7%|17.5–17.6%|78.6–79.2%|

Raw timing and library hashes: `final-vs-committed.json` and `final-vs-committed-repeat.json`. There is no new VBM comparison in this continuation.

## Additional candidates actually implemented and compared

|Candidate|Disposition|Evidence|
|---|---|---|
|Scalar critical-model adjoint / direct polynomial adjoint|Passes tested precision, slower or no useful gain|`hybrid-six-reverse-*`, `direct-adjoint-*`|
|Fixed-angle endpoint order 16/32|Passes; no useful gain over selected lower order|`fixed-angle16-*`, `fixed-angle32-*`|
|Fixed-angle interior 4, end 12|Reject: one independent pure-LD component exceeds the unchanged budget (ratio1.078)|`physical-four-independent.json`|
|Fixed-angle interior 5, end 10|Reject: 15/240 independent failures, worst ratio about10|`physical-five-end10-independent.json`|
|Fixed-angle interior 5, end 12|Passes all saved/broad/holdout and 240 independent checks; measured improvement versus order6 is <=about1%, retain order6|`physical-five-end12-*`|
|Eulerian/fixed-radius parameter transport|Reject: 239/240 independent components pass; additional broad failures|`eulerian-radius-*`|
|Early ordinary moments / retained negative-hint model|Reject: LD becomes slower|`local-geometry4-early-*`, `retained-ordinary-use-*`|
|Physical ordinary fallback first|Passes; improvement about1–2%, no selected change|`physical-ordinary-*`|
|Three-point spatial consistency plus reduced initial minimum|Passes; no measured improvement|`coarse-spatial-*`|
|Lazy stationary polynomial construction|Passes; no measured improvement|`lazy-stationary-*`|
|Remove pole-distance refusal from optional hints|About3–5% improvement only in large LD; retain the existing geometric guard|`relaxed-pole-hint-*`|
|Inline cubic candidates / retained physical-core derivative reuse|Passes; no robust whole-integrator improvement|`inline-cubic-*`, `retained-core-*`|
|Shared complex reciprocals, all seeds retained|Passes; no useful whole-integrator gain|`shared-complex-*`|
|Direct tangent coefficient evaluation rather than radial-polynomial cache|Passes; slower in whole integration|`direct-tangent-*`, `coefficient-cost.json`|
|Sparse central radial seeds|Reject: only111/120 broad conditions pass|`hybrid-central-probe-*`|

The coefficient-cost diagnostic explicitly measures the tradeoff: cached construction is about17us versus about4us for primal-only construction; direct tangent queries cost about0.9us each versus about0.1us cached. The break-even is roughly16 tangent queries. This isolated diagnostic does not predict an unmeasured whole-integrator speedup; the direct implementation was benchmarked and rejected.

Earlier retained trials also cover elliptic/four-real-fold charts, frozen/balanced/global chart flows, endpoint cofactor rules, fixed product gradients, larger angular cells, and lower-order endpoint rules. Their raw failures remain in this evidence directory; none was silently promoted.

## Frozen final provenance

`final-selection-20261028/manifest.json` records the source hashes, build settings, binaries, test evidence and timing artifacts. The source snapshot, scoped patch and tested public native module are retained there. The final formatting/maintenance pass produced a C ABI binary byte-for-byte identical to the measured `final-selected.so` (SHA256 `c1c904ecb28693c2815228301a39101152896f75ef8b16fd6b38e81fbad88354`). The final rebuilt native module also passes all30 CTest tests and all88 public physical-coordinate checks.
