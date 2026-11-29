# Source-neighborhood completeness-certificate experiment

Result: reject these prototypes for the production integrator. No production source, acceptance gate, error tolerance, gradient path, or public API was changed. This is a bounded feasibility experiment, not an achieved integration speedup.

## Question and implementation

Can a neighborhood in source (X,Y) carry reusable event-exclusion proofs, so that each nearby query avoids rebuilding the complete degree-28 resultant? Binary currently retains radial occupancy counts and empty witnesses between stages; triple already retains event proposals, but recomputes global completeness. Binary's quartic-specific counting formulas cannot directly classify the triple sextic.

`source_box.hpp` is an isolated snapshot of the current resultant implementation with independent uncertainty in X and Y added to the coefficient balls. It encloses a square with halfwidth delta, with rho and lens geometry fixed. Rounding arithmetic and determinant construction are preserved. Three bounded probes were implemented:

1. Global resultant over one common radial domain, then the existing sign/variation subdivision rules (256 evaluated nodes, depth 12). Simple cells are candidate root cells, not accepted physical-event inclusions.
2. Direct coefficient formation on each of 64 radial subintervals; retain only cells with a strict common coefficient sign.
3. Direct physical F/F_t interval exclusion on two projective angular charts. `physical_box.hpp` adds the same independent source intervals to the current Ray constructor. Alternate radial/angular bisection, depth 24, budget 16384 evaluations; every unexcluded or unvisited box remains unresolved. No discarded box is silently accepted.

The 9 geometries are the previous saved direct-integrator cases. Global widths: 0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2 times rho. Local widths: 0, 1e-4, 1e-3, 1e-2 times rho. Physical widths: 0, 1e-3, 1e-2 times rho. The global/local common domain is the current center-domain squared range padded by factors .9/1.1; the physical probe uses the center radial domain. These are feasibility domains, not a proof that a whole neighborhood's complete physical support lies within that domain.

## Observations

For contact and large, at zero source width the global probe has 12 simple candidate cells and no unresolved cells. At halfwidth 1e-10 rho it has zero simple candidate cells and exhausts the subdivision budget. At halfwidth 1e-3 rho it cannot exclude any radial cell.

Direct formation on 64 local intervals does not rescue the approach:

| Case | Empty cells, zero width | Empty cells, halfwidth 1e-4 rho | Empty cells, halfwidth 1e-3 rho |
|---|---:|---:|---:|
| contact | 52/64 | 1/64 | 0/64 |
| large | 52/64 | 1/64 | 0/64 |

The 64 local constructions cost roughly 11–14 ms in this probe. That is construction cost before event or flux integration; it is not a matched comparison against the production support timer.

Physical exclusion tolerates source width better in easy cases but this simple traversal is too expensive for the intended contact path. At halfwidth 1e-3 rho, contact and large both exhaust 16384 evaluations, costing roughly 6–7 ms. They exclude only about 30% and 27% of normalized (R,t,chart) area, respectively. This area is not a flux fraction or a speedup forecast. DFS traversal and budget affect those fractions; the conclusion applies to this prototype, not every possible physical proof cache.

## Interpretation and next design constraint

Independent source error balls lose correlations through the cancelling discriminant determinant. Moving the same method to smaller radial cells does not resolve that failure. Caching these enclosures would retain little useful coverage and add expensive construction.

A useful neighborhood certificate must preserve source dependence (for example a centered polynomial/affine representation with a rigorously bounded remainder), or certify local event tubes and their complement without forming the uncertain discriminant this way. A pointwise root continuation alone still cannot establish completeness. Neither alternative is implemented or measured here. Do not introduce this prototype into PreparedRegularSupport.

## Validation and reproduction

Run `bash evidence/triple_source_certificate/build.sh` from the canonical checkout. All measured runs are pinned to CPU0 with one worker and compilation finished first. Raw results include 72 global, 36 local and 27 physical rows. Nine zero-width snapshots match all 29 incumbent coefficient centers AND error radii exactly (261 checks). 18792 sampled coefficient centers lie in the corresponding box-coefficient enclosure. Samples are diagnostics, not an independent mathematical proof of the interval arithmetic. Physical excluded plus unresolved area sums to one for every row.

An additional `_GLIBCXX_ASSERTIONS` build executes the same inputs; see debug-checks.log. UBSan could not link because the installed compiler references missing `/usr/lib64/libubsan.so.1.0.0`; no sanitizer pass is claimed. No end-to-end flux, VBM comparison or derivative benchmark was run, because production code was not changed and the feasibility gate failed. Existing measured production performance remains the prior result, not a result of this experiment.

Inputs, copied experimental headers, build command, raw outputs and source hashes are retained in this directory. Existing dirty/untracked checkout work was preserved.
