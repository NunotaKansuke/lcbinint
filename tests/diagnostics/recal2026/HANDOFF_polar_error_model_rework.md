# Polar error-model rework handoff

## Current selection

- Branch: feature/boundary-error-and-discriminant-support; HEAD 285ce8e45f97b103c06ef990379e7d0dc9b3b33a. Uncommitted.
- Angular controller remains the validated conservative Simpson/Boole route: radial discovery bins 4, angular ratio 64, depth 16, map budget 1,000,000.
- Radial LD uses embedded Gauss-7/Kronrod-15 when discovery used less than one eighth of the map budget. Heavy discovery retains the cheaper cached Simpson rule with the same requested tolerance.
- Solved physical limb roots, boundary uncertainty, exact uniform radial primitive and all existing angular guards remain.
- Exposes discovery_lattice_maps, radial_quadrature, angular_error_model and angular panel-type diagnostics. Upstream route skips return unaccepted with infinite indicated error.

## Evidence

- Paired full corpus: 7,216 inputs / 14,432 conditions; CPU0, 1 thread, warm1 + median3, order alternates by 32-input shard; center-image/initial-caustic setup excluded.
- LD 1e-4 median speedup versus previous arithmetic optimization: 1.1858758752. Uniform and 1e-3 effectively unchanged.
- New saved-reference precision disagreements: 0; newly rejected conditions: 0. Existing 1361, 1366, 3486 discrepancies and 5 rejected conditions remain.
- Repeated independent matrix: 798 conditions, 795 reference-validated / 3 uncertain, no validated false accepts.
- Regenerated-reference regression: 432 conditions, 423 accepted; 9 upstream route skips are unaccepted, not claimed successful.
- Final source-frozen holdout seed 202610140419: 216 conditions, all references stable, all accepted, zero false accepts.
- Analytic/API/known-counterexample checks: 32 pass. Fixed polar 32/64: 424 values bit identical.

## What did not work

- The original indicator is much larger than saved-reference differences: median about 79--229 at 1e-4. Almost all budget is angular; corrected Boole values are charged uncorrected Simpson defects, plus conservative branch/seed guards.
- Corrected-value contraction alone failed 3 independently referenced requests.
- Coarse ratio-256 matched Boole/Gauss3 + angular-tip transforms failed full-corpus IDs 1132, 3107, 5026; ratio-64 variant failed 4344, 6607. Both full runs have REJECTED.md.
- Gauss5 plus proper propagation of the subtracted/re-added background value resolved 6607.
- Initial-discovery footprint witnesses resolved 4344 (1.66e-3 discrepancy at requested 1e-3 to 1.28e-4), including checks after angle transforms. Ratio-256 witness version passed targeted failure cases and the repeated matrix, but the 392-input paired pilot was slower in all four groups. It is not adopted or full-corpus precision-certified.
- Unconditional radial GK15 introduced 12 new map-budget failures in high-magnification heavy-discovery cases. The selected method-choice rule restores their original map counts and acceptance.

## Files

- Full selected raw data / source snapshots / manifest: tests/diagnostics/results/recal2026/polar-speed-20261014/selected-hybrid-full/
- Detailed report: tests/diagnostics/results/recal2026/polar-quadrature-rework/REPORT.md
- Updated figures: figures/recal2026/polar-radial-hybrid-vbm-six-panel/
- Rejected final angular prototype: tests/diagnostics/results/recal2026/polar-quadrature-rework/rejected-angular-witness/ (source, headers, bindings, compiled extension and hashes).
- Do not overwrite or reinterpret rejected final-named campaigns as accepted.

## Remaining work

Angular overestimation and substantial 1e-3 speed improvement remain unresolved. A safe redesign needs to preserve source-limb angular contact/branch/wing coverage while reducing the cost of checking it. Smaller global safety factors or sampled convergence alone are not sufficient. certified=false and complete_error_model=false must remain. Existing reference/native precision-floor cases need separate resolution. No merge or push was performed.

Selected source SHA256: e9ac4740012135b5efa40f84762ce3cdc9e38e30795a3d6e51e756c0101e36fe
