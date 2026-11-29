# Triple algebraic work reduction

Baseline: the implementation measured in `../vbm_point_comparison_audit_20261024/`, after contact69. This is a further optimization of the direct point integrator, not light-curve timing. No production default, requested tolerance, quadrature safety factor, or image-coverage requirement changed. See COMPARISON.md for all nine configurations, both requested tolerances, both profiles, and all three VBM methods.

## Implemented changes

1. Reuse each accepted scalar Newton/line-search evaluation as the next angular-root iterate and final scalar estimate. Formerly the same radius/angle was evaluated again. Existing sign-bracket/Krawczyk certification and local quad promotion remain.
2. At fixed polar radius, combine the primary deflection exactly: z-m0/conj(z) = (R-m0/R)*unit. Physical boundary values, angular derivatives and R/t interval jets now use this identity and explicitly evaluate the two remaining lenses. This removes a complex inversion and reduces cancellation; no lens mass is omitted. Original lens-map residual/derivative tests remain independent of this transformed expression.
3. Weight the value quadrature errors by the actual nonnegative profile coefficients, just as flux is combined: (1-u)*f0+u*fh. Radial difference and interpolation-detail errors use these coefficients, angular-inner error uses u, and endpoint uncertainty retains a conservative maximum of the two weighted radial weights. The factor-two difference safety and interpolation-detail floor are unchanged. Gradient and strict-reference controllers retain their incumbent policy. A fixed-panel regression verifies unchanged component values and the exact half weighting at u=0.5.
4. Tighten the existing inner/outer radial domain bounds using guarded triangle inequalities before building the global Bernstein tensor. Each accepted endpoint excludes the entire remaining radial domain. Geometry/source work is not cached as a flux result.
5. Broad global boxes first use the existing cheap Bernstein convex-hull exclusions; full Jacobian/Krawczyk work is deferred until the radial width is at most 2% of 1+R and chart width at most 0.05. This is a cost heuristic only. Unresolved boxes remain in the frontier and are subdivided. All local uniqueness proofs, covered-region reuse, explicit budgets, and double/quad fallbacks remain in force.

Rejected trials are retained in the evidence: loosening LD angular brackets to 1e-10 caused more local quad samples and slowed some conditions; the final bracket policy is unchanged. A finite-only outward-rounding helper had no convincing gain and was removed. Skipping all Bernstein Jacobian tests, or postponing them too far, increased work and was rejected. Current event_surface.hpp is identical to the baseline snapshot.

## Matched measurements

The installed VBM 5.5 binary is called through the same C ABI shim as algebraic. Each C++ steady_clock timer encloses the numerical kernel only. Frame transformation, Python/ctypes dispatch, object construction, and SetLensGeometry are outside timing; algebraic support discovery is inside. No light-curve point/hex routes. Geometry is warm and every flux is recomputed. CPU affinity 0, sequential calls, no overlapping timing/reference jobs. Absolute tolerance zero, relative tolerance 1e-3 and 1e-4, uniform source and linear u=0.5. Singlepoly, Multipoly and Nopoly are measured separately.

The main shuffled matrix has nine original points plus eight distinct nearby coordinates per geometry. After one warmup, eight repeated original calls and eight fresh-coordinate calls are recorded. There are 3,072 measured calls including the previous algebraic binary and diagnostic controls. `summary.csv/json` preserves all results and failures. The source profiles and coordinates are unchanged from the preceding VBM comparison audit.

For a less noisy before/after comparison, `paired_stream.py` uses two persistent, separate processes, one implementation per process, pinned to the same CPU. Requests alternate before/after order at identical coordinates; numerical timers remain inside C++. Nine original-point warmups are excluded, followed by four cycles of the same eight distinct coordinates. There are 32 pairs per condition, 36 conditions, **1,152 measured pairs**. Different shared libraries never coexist in a numerical worker. Every measured value is checked against the strict reference and its reported error before timing summaries are accepted.

Paired before/current speed ratio across conditions: **median 1.254**, minimum **1.037**, maximum **1.453**. All 36 paired condition medians improve. The independent short main matrix contains some small apparent regressions (fresh-source ratio range about 0.93–1.61), consistent with shared-host variability; those samples are retained rather than discarded.

Selected paired medians in milliseconds:

| Fixture | rtol | Profile | Before | Current | Median pair speed ratio |
|---|---:|---|---:|---:|---:|
| regular | 1e-4 | uniform | 0.364 | 0.339 | 1.07 |
| regular | 1e-4 | LD 0.5 | 0.773 | 0.530 | 1.45 |
| contact | 1e-4 | uniform | 2.832 | 2.165 | 1.30 |
| contact | 1e-4 | LD 0.5 | 4.190 | 2.964 | 1.42 |
| large | 1e-4 | LD 0.5 | 6.432 | 4.909 | 1.31 |

Selected main-matrix fresh-coordinate medians, milliseconds (all engines measured in that matrix, not mixed with the paired table):

| Fixture | rtol | Profile | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---|---:|---:|---:|---:|
| regular | 1e-4 | uniform | 0.293 | 0.203 | 0.293 | 0.463 |
| regular | 1e-4 | LD 0.5 | 0.515 | 0.203 | 0.288 | 0.547 |
| contact | 1e-3 | uniform | 2.096 | 0.535 | 0.775 | 1.733 |
| contact | 1e-3 | LD 0.5 | 2.578 | 10.302 | 13.718 | 33.038 |
| contact | 1e-4 | uniform | 2.052 | 0.944 | 1.218 | 2.754 |
| contact | 1e-4 | LD 0.5 | 3.146 | 53.048 | 60.352 | 143.599 |

Contact uniform remains about 2.2x slower than Singlepoly at 1e-4. Ordinary regular-position LD is still slower than Singlepoly. These targets are not complete. Representative contact LD remains strongly faster. Exact ratios vary on this shared host; the paired experiment supports the implementation improvement, not a universal performance claim.

## Validation

- Debug header suite: **14/14**. Full native suite: **17/17**, including core binary/native tests and prepared triple support.
- 96 randomized/global-support cases, including small companions: all complete, all physical stationary events match the previous implementation within 1.34e-15 in radius plus circular angle. Total boxes 43,090 -> 43,854; fewer expensive tests, rather than a universal reduction in boxes, account for the gain. Domain bounds are also checked by empty exterior angular topologies in the event tests.
- Main matrix: current algebraic **576/576 converged**, every value within requested tolerance and reported error plus strict-reference error. 162 preserved strict references (rtol=1e-8, atol=0, maximum_refinements=1024) cover every unique source/profile. Maximum discrepancy is 4.335e-4 at requested 1e-3 and 4.653e-6 at requested 1e-4.
- Paired stream: all **2,304** measured before/current calls pass requested and reported-error checks against those references.
- Additional original/contact/near-grazing study: **64/64** current conditions converge within requested and reported errors using 32 preserved strict references. Twelve near-grazing points approach six smooth caustic locations on both sides at rho*(1 +/- 0.001). Median speed ratio 1.208; this is not exact degenerate tangency certification.
- LD coefficients 0.2 and 1.0: **16/16** current calls pass against eight newly computed strict full-support references, including regular, contact, large source and planetary geometries. These explicitly test the new profile error weighting away from u=0.5.
- Public API audit: 36/36; parameter derivative evaluations remain zero for value calls. Budget 1 fails closed. Analytic derivatives pass 10 parameters x 2 FD steps x 2 parameter conventions; fixed-panel gradient and frame tests also pass.
- Singlepoly and Multipoly remain finite and within requested tolerance throughout their main matrices/controls. The previous **16 nonfinite Nopoly calls** at the original exactly symmetric LD source reproduce and remain listed as failures. Nearby fresh-coordinate Nopoly calls are finite. No such values are counted as successful speed wins.

Strict references share angular/root machinery with the optimized algebraic engine; their tighter settings do not constitute independent mathematical ground truth. VBM is a separate algorithmic cross-check. Previously saved independent quadrature tests and current lens-map, interval, gradient and exhaustive-support tests provide complementary evidence. Reported errors remain numerical estimates rather than universal rigorous flux bounds.

## Reproduction

`kernel.cpp` plus `kernel-build.sh`: installed-binary VBM/direct algebraic shim. `run.py`: full three-method and baseline matrix. `summarize.py`: per-value accuracy and failures; references/ links to the preserved comparison-audit reference set. `paired_stream.py`: balanced persistent-process comparison. `paired_grazing.py`: additional contact timings and reference checks. `ld_extremes.py`: extra profiles. `make_report.py`: all-method comparison table and paired summaries. Source/build identities, the pre-change binary, retained source snapshots and hashes are in provenance.json and final-source.tar.gz. No commit or push was made.
