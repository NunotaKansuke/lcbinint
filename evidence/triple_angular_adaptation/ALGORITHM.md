# Angular work allocation and fixed-radius value evaluation

## Adopted candidates

The nested Gauss-Chebyshev-II rule already removes the square-root angular endpoint weight. The new implementation retains that rule and every evaluated canonical node. Instead of forcing every radius to follow the angular level of the most difficult sibling, `RadiusWorkspace::refine_local` compares its own adjacent-rule difference with a local budget. The budget is based on the limb component itself (not the larger uniform component); the global integral still uses its existing weighted error estimator and requested relative tolerance. Higher panel ceilings eventually tighten the local budget, so this policy does not introduce a permanent angular error floor. Repaired workspaces retain their repaired result rather than entering a non-advancing refinement loop. Strict reference and parameter-gradient routes retain the incumbent refinement policy.

For value samples at one fixed radius, the primary deflection is evaluated analytically as `(R-m0/R)*unit`. The source norm, primary deflection, and primary shear are computed once per radius. Only the other two lenses require per-node complex inverses. Roundoff and angular sensitivity are still estimated; unresolved samples still enter the existing local precision path. Parameter derivatives are not evaluated by this value route. The direct physical evaluator and strict/gradient sample routes remain available for comparisons.

## Explored and rejected

* Independent-root secant prediction between neighboring radii: passed 324 direct-input checks, but did not give a clear runtime gain. The initial full-map scan was particularly costly; a bounded neighbor search was also tested.
* Pair-centre and squared-half-gap prediction, inspired by binary `(m,v)` transport: avoids singular individual-root extrapolation near a fold. Kept original physical interval acceptance and root-count witness. Passed the same direct-input matrix; no clear improvement over the candidate without prediction, so not retained.
* Tangent-half-angle rational integration: rotate the chart to an arc midpoint, divide the sextic boundary numerator by its two endpoint factors, and integrate the quartic remainder with the same square-root weight. A standalone trial agreed with high-order physical integration near machine precision on selected arcs. An integrated trial added an estimated deflation-residual contribution and retained the old expression on rejected arcs. It passed the direct-input matrix, but coefficient construction and conditioning costs made representative contact LD substantially slower. Its coefficients/error treatment are experimental, not a validated general replacement. Source and raw results are preserved as `rational-trial-*`, `rational.cpp`, `rational.log`, and `screen-paired-rational.json`.

No flux-result caching, tolerance relaxation, new whole-query quad route, or change to event completeness was introduced.
