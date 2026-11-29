# Triple algebraic contact proof optimization

## Result and scope

Implemented proof-cost and diagnostic-work reductions on the experimental algebraic branch. The baseline is the immediately preceding triple_contact_uniform_optimization_20261025 final implementation, not the earlier seed/LD stage. The final accepted code changes only radial_events.hpp, physical_jet.hpp and integrator.hpp, with extended physical enclosure tests and design documentation. No tolerance/safety-factor relaxation, flux cache, branch/worktree/default change or commit/push.

## Balanced exact-contact timings

These are the preferred performance estimates for the 64 retained contact/large/collinear/near-grazing conditions. Persistent before/current workers evaluate the same exact source/profile/tolerance in 32 balanced alternating pairs after five warmups. One CPU (0), full support/proofs plus integral inside the C++ timer. Source-frame conversion and Python dispatch are outside the timer.

All **4096** timed calls pass requested and reported-error comparisons. Across 64 condition medians, speed ratio before/current has median **1.166**, range **1.031–1.232**; **64/64** conditions are faster. The twelve near-grazing locations alone (48 profile/tolerance conditions) have median ratio **1.171**. These bounded results are not a universal speedup claim.

| Fixture | Profile | rtol | Before ms | Current ms | Median paired speed ratio |
|---|---|---:|---:|---:|---:|
| contact | uniform | 0.001 | 1.613 | 1.503 | 1.077 |
| contact | uniform | 0.0001 | 1.765 | 1.635 | 1.076 |
| contact | LD 0.5 | 0.001 | 1.918 | 1.789 | 1.075 |
| contact | LD 0.5 | 0.0001 | 2.358 | 2.175 | 1.063 |
| large | uniform | 0.001 | 1.899 | 1.860 | 1.062 |
| large | uniform | 0.0001 | 3.344 | 3.176 | 1.069 |
| large | LD 0.5 | 0.001 | 3.193 | 3.122 | 1.033 |
| large | LD 0.5 | 0.0001 | 10.411 | 9.885 | 1.031 |

Ratios are medians of per-pair before/current ratios; they need not equal the ratio of marginal median times. CONTACT_TIMINGS.md contains all 64 conditions.

## Cross-check of timing variability

The older block-timed standalone study (four measured repeats per engine, with engine order alternated by fixture) gave median ratio 1.171, with ten slower conditions. The original large-source LD point at rtol=1e-4 appeared 20% slower despite identical magnification, node count, quad count, radial count and event-box count. This unresolved timing discrepancy motivated the balanced exact-point study above; that condition gives ratio 1.031 there. All block-timed data, including apparent regressions, remain in paired.json. They were not silently excluded.

The distinct-coordinate persistent matrix also passes all 2,304 before/current calls. Its 36 condition medians have speed ratio median 1.053, range 0.998–1.113. Ordinary contact gains there are about 5–7%, consistent with smaller benefits than near-grazing refinement-heavy points.

## Stage attribution

Separate stage timers at rtol=1e-4, milliseconds; stage medians need not sum to the median total:

| Fixture/profile | Global discovery before/current | Flux/frontier before/current |
|---|---:|---:|
| contact/uniform | 1.070 / 0.980 | 0.614 / 0.575 |
| contact/LD | 1.072 / 1.004 | 1.312 / 1.314 |
| large/uniform | 1.099 / 1.048 | 0.838 / 0.805 |
| large/LD | 1.171 / 1.131 | 3.144 / 3.141 |

Global proof work is reduced by postponing unnecessary tests/scales and avoiding a complete centre jet. Frontier diagnostics no longer scan all retained radii on every refinement. Dependent squares also tighten interval enclosures without weakening them. No isolated causal speed factor is claimed for any one change; IMPLEMENTATION.md gives the formulas and rejected ablations.

## All three VBM methods

Direct native point kernels, rtol=1e-4, atol=0, eight distinct nearby coordinates after geometry warmup; milliseconds:

| Fixture | Profile | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---|---:|---:|---:|---:|
| regular | uniform | 0.131 | 0.206 | 0.259 | 0.439 |
| regular | LD 0.5 | 0.140 | 0.234 | 0.265 | 0.449 |
| contact | uniform | 1.782 | 0.853 | 1.357 | 2.625 |
| contact | LD 0.5 | 2.266 | 42.975 | 55.719 | 145.027 |
| large | uniform | 2.112 | 0.786 | 1.076 | 2.549 |
| large | LD 0.5 | 4.351 | 51.693 | 68.074 | 165.628 |
| planet | uniform | 0.151 | 0.267 | 0.389 | 0.871 |
| planet | LD 0.5 | 0.217 | 0.397 | 0.538 | 1.226 |
| far | uniform | 0.082 | 0.184 | 0.230 | 0.389 |
| far | LD 0.5 | 0.087 | 0.179 | 0.234 | 0.393 |

COMPARISON.md reports all nine geometries, both tolerances (1e-3/1e-4), both profiles, and the before/current results. Cross-method matrix timings and persistent balanced before/current timings are separate experiments; their absolute times must not be mixed to compute a speedup. Uniform contact still loses to Singlepoly and Multipoly in this matrix.

## Numerical validation

- Final native **17/17** and Debug **14/14** tests pass. Extended physical tests compare every interval jet entry against the preserved generic-product-rule quad evaluator at 200 centres and 800 corners. Dependent-square endpoint tests include subnormal and near-overflow inputs; existing physical-map first derivatives, global support, primitive gradient and strict-value tests remain.
- Main current algebraic matrix: **576/576** finite/converged and within both the requested tolerance and reported error plus strict-reference error. Maximum measured relative discrepancies: 4.335e-4 at request 1e-3; 4.653e-6 at request 1e-4. No absolute tolerance is used.
- Persistent distinct-coordinate pairs: **2,304/2,304** measured before/current calls pass. Balanced exact-contact pairs: **4,096/4,096** measured calls pass. Stage calls use the same numerical gates.
- Retained 64-condition standalone contact/grazing matrix also passes all requested/reported-error gates against 32 preserved strict references.
- Newly generated near-contact offsets: **48/48** values pass against 24 strict references (12 locations near both sides of six contacts, coefficients 0 and 0.5, both tolerances). Maximum measured relative discrepancy 5.237e-05. Inputs, random seed 812603, commands and raw outputs are retained in contact-heldout.json.
- Regular held-out source/radius matrix: **72/72** pass (12 configurations, coefficients 0/0.5/1, two tolerances), maximum relative discrepancy 6.912e-08. Extra coefficients 0.2 and 1 on four geometries: **16/16** pass.
- Public values **36/36** pass and match the final standalone evaluator within 1e-10; value-only parameter-derivative counts remain zero. Event-box budget 1 fails closed.
- Public gradients pass ten parameters at two central-difference steps in both parameter conventions (**40 comparisons**). This is gradient validation, not LightCurve timing.
- VBM Singlepoly **640/640** and Multipoly **576/576** measured calls meet requested relative accuracy. Nopoly retains **16 nonfinite original-point symmetric LD calls**, leaving 624/640 valid. Fresh-coordinate Nopoly calls in the table are finite and pass. All failures remain recorded.

References are the preserved full-support standalone integrator at rtol=1e-8, atol=0, maximum_refinements=1024. Shared angular/root machinery means agreement with those references alone is not independent proof of correctness. VBM provides a different algorithmic comparison; no method is designated universally correct from agreement. Flux errors remain numerical estimates. Exactly degenerate tangency and production-wide coverage are not certified here.

## Reproduction and provenance

Canonical checkout /rogue1_8/nunota/lcbinint/experiments/algebraic_boundary, branch experiment/algebraic_boundary, HEAD 50d5073e138329ea36beb5fcace504605096684a plus preserved local changes. Installed VBM 5.5: explicit Singlepoly/Multipoly/Nopoly, LDlinear, a1=u, a2=0, Tol=0, RelTol=rtol; MultiMag for uniform, MultiMagDark(...,0) for LD. Annulus counts remain recorded. Regular/far one-annulus LD behavior is unchanged.

All final timed jobs run sequentially on CPU 0 after native/Debug builds and tests complete. Native numerical support/proof/integration is inside C++ steady_clock timers, frame conversion and wrapper dispatch outside. Geometry is warmed equally; every flux is recomputed. The method matrix uses one warmup plus eight original-point and eight fresh-coordinate calls. paired_stream.py alternates before/current calls over the same fresh coordinates. paired_contact_stream.py measures 32 balanced pairs at each exact contact source. No worker is left running after closeout.

kernel-build.sh and build-point.sh reproduce the evaluators using build-triple-native. run.py, summarize.py, paired_stream.py, stages.py, paired_grazing.py and paired_contact_stream.py reproduce timing studies. contact_heldout.py, heldout.py, ld_extremes.py, audit_public.py, check_budget.py and tests/triple_algebraic/validate_public.py reproduce numerical gates. before-source.tar.gz, final-source.tar.gz and provenance.json preserve source/binary identities and hashes. Trial snapshots and data retain rejected component decomposition, tighter disk variation and extra contraction proofs. No experimental partial-domain code or image-disk theorem change remains in the final source.
