# Triple algebraic: uniform domains and contact discovery

## Result

Uniform-source regular values now use the same certified image domains as LD. The former LD-only gate explained the uniform/LD cost gap. Global contact discovery uses less interval-arithmetic work and no speculative expansion of certified event boxes. No flux cache, tolerance relaxation, new worktree, commit, push, or backend-default change.

Compared with the immediately preceding seed/LD optimization, persistent balanced pairs give:

| Fixture | Profile | rtol | Before ms | Current ms | Median paired speed ratio |
|---|---|---:|---:|---:|---:|
| regular | uniform | 0.001 | 0.245 | 0.135 | 1.803 |
| regular | uniform | 0.0001 | 0.263 | 0.155 | 1.690 |
| regular | LD 0.5 | 0.001 | 0.134 | 0.136 | 1.012 |
| regular | LD 0.5 | 0.0001 | 0.186 | 0.183 | 0.987 |
| contact | uniform | 0.001 | 1.965 | 1.642 | 1.180 |
| contact | uniform | 0.0001 | 2.063 | 1.759 | 1.175 |
| contact | LD 0.5 | 0.001 | 2.174 | 1.908 | 1.159 |
| contact | LD 0.5 | 0.0001 | 2.793 | 2.588 | 1.121 |

The paired speed ratio is the median of matched per-input ratios, not the ratio of the two marginal median times. Regular LD is essentially unchanged. Across all 36 source/profile/tolerance conditions, the median speed ratio is 1.127, with condition medians spanning 0.969–1.803; this is not a universal speedup.

## Fixed-cost attribution

Separate stage timers, rtol=1e-4, milliseconds. Each entry is a stage median, so sums need not equal the median total:

| Fixture/profile | Seed and regular proof before/current | Global discovery before/current | Flux integration before/current |
|---|---:|---:|---:|
| regular/uniform | 0.054 / 0.054 | 0.000 / 0.000 | 0.209 / 0.102 |
| regular/LD | 0.054 / 0.055 | 0.000 / 0.000 | 0.109 / 0.107 |
| contact/uniform | 0.001 / 0.001 | 1.426 / 1.147 | 0.629 / 0.653 |
| contact/LD | 0.001 / 0.001 | 1.448 / 1.078 | 1.409 / 1.344 |
| large/uniform | 0.001 / 0.001 | 1.575 / 1.218 | 0.913 / 0.949 |
| large/LD | 0.001 / 0.001 | 1.542 / 1.143 | 3.157 / 3.003 |

Contact global discovery drops by about 20–26% in this attribution study. Uniform regular integration drops from about 0.209 to 0.102 ms; its seed/proof stage remains about 0.054 ms. The remaining contact costs include complete support discovery and flux integration. Uniform contact remains slower than Singlepoly.

## Direct comparison with all VBM methods

Fresh-coordinate medians, rtol=1e-4, atol=0, milliseconds:

| Fixture | Profile | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---|---:|---:|---:|---:|
| regular | uniform | 0.131 | 0.219 | 0.259 | 0.438 |
| regular | LD 0.5 | 0.143 | 0.183 | 0.266 | 0.447 |
| contact | uniform | 1.626 | 0.851 | 1.218 | 2.781 |
| contact | LD 0.5 | 2.642 | 42.114 | 57.764 | 136.177 |
| large | uniform | 1.943 | 0.775 | 1.004 | 2.409 |
| large | LD 0.5 | 4.128 | 51.507 | 68.887 | 165.585 |
| planet | uniform | 0.166 | 0.269 | 0.360 | 0.820 |
| planet | LD 0.5 | 0.170 | 0.494 | 0.538 | 1.330 |
| far | uniform | 0.081 | 0.175 | 0.229 | 0.321 |
| far | LD 0.5 | 0.084 | 0.208 | 0.234 | 0.332 |

COMPARISON.md contains every one of the 36 conditions at both requested tolerances. These process-based method medians and the persistent paired medians above are separate experiments; absolute timings vary.

## Additional contact coverage

The retained 64 contact/large-source/near-grazing conditions all pass requested and reported-error comparisons with 32 preserved strict references. Median before/current speed ratio is 1.097, range 0.877–1.412; 59/64 conditions are faster. Five conditions are slower and are retained. Twelve near-grazing points cover both sides of six smooth caustic contacts. Exactly degenerate tangency is not certified by this campaign.

## Accuracy and public contracts

- Final Release native tests: **17/17 pass**. Final Debug tests: **14/14 pass**. The scalar midpoint fallback also passes the extended 2,000-trial quad enclosure test with SSE2 selection disabled.
- The enclosure tests include midpoint, 7/16 and general interval weights, near-overflow and subnormal coefficients, plus direct quad checks of first-difference hull endpoints. Existing physical-map, event coverage, gradient and strict-value tests remain.
- Main measured algebraic calls: **576/576 finite, converged and within requested relative tolerance**; all also lie within the reported error plus strict-reference error. Maximum measured relative discrepancies are 4.335e-4 at request 1e-3 and 4.653e-6 at request 1e-4. No absolute tolerance is used.
- Persistent before/current measurements: **2,304/2,304** calls pass the same accuracy/error checks. Stage measurements apply the same checks.
- Held-out source/radius campaign: **72/72** public values pass for 12 new configurations, LD coefficients 0, 0.5 and 1, and both requested tolerances; 36 strict full-support references. Maximum relative discrepancy 6.912e-08. Exact inputs are saved in heldout.json.
- Additional LD coefficients 0.2 and 1 on regular/contact/large/planet fixtures: **16/16** pass requested and reported-error checks against eight strict references.
- Main public API audit: **36/36** pass and agree with the final standalone C++ evaluator within 1e-10. Value-only parameter-derivative evaluation counts remain zero. Event budget 1 fails closed.
- Public gradients pass ten parameters at two central-difference steps in both VBM and lcbinint parameter conventions (**40 comparisons**). This is correctness validation, not LightCurve timing.
- Singlepoly **640/640** and Multipoly **576/576** measured calls meet requested accuracy. Nopoly retains the known **16 nonfinite original-point symmetric LD calls** (624/640 valid). Nearby fresh-coordinate Nopoly values pass. No failed call was counted as a fast successful evaluation.

Strict references use the preceding unoptimized full-support C++ integrator at rtol=1e-8, atol=0, maximum_refinements=1024. They share some angular/root machinery with the current integrator. VBM adds an algorithmically separate comparison; neither implementation is declared universally correct merely from agreement. Flux errors remain numerical estimates. This bounded campaign is not production-wide certification.

## Timing and reproduction

Checkout: /rogue1_8/nunota/lcbinint/experiments/algebraic_boundary, branch experiment/algebraic_boundary, HEAD 50d5073e138329ea36beb5fcace504605096684a plus preserved local changes. Installed VBM 5.5 binary; explicit Singlepoly/Multipoly/Nopoly selection, linear profile a1=u, a2=0, Tol=0, RelTol=rtol. MultiMag for uniform, MultiMagDark(...,0) for LD. VBM annulus counts are recorded, including the one-annulus regular/far LD cases.

All performance runs are sequential, pinned to CPU 0 with one worker. Native C++ steady_clock surrounds support construction/proofs plus integration. Frame transformation, lens-geometry setup and Python dispatch are outside the timer, consistently with the preceding benchmark. Build/tests finish before final timed comparisons. Matrix inputs have one warmup followed by eight original-point repetitions and eight distinct nearby coordinates; all methods use the same inputs. Persistent pairs alternate engine order over the same eight coordinates for four cycles. Stage counters use two cycles. No flux-result cache exists.

kernel-build.sh and build-point.sh reproduce the native evaluators after the existing build-triple-native build. run.py / summarize.py produce the method matrix; paired_stream.py and stages.py measure before/current costs; paired_grazing.py, heldout.py, ld_extremes.py, audit_public.py and check_budget.py validate additional cases/contracts. tests/triple_algebraic/validate_public.py verifies gradients against same-engine central differences.

IMPLEMENTATION.md explains proof-preserving changes and rejected experiments. final-source.tar.gz and before-source.tar.gz preserve source closures; provenance.json records source and binary SHA256 identities. Trial measurements and initially invalid sample-count assertions are retained: uniform angular lengths are analytic, so both uniform paths report zero value samples and sample-count reduction is not a meaningful uniform test. The final tests validate uniform domain correctness and measure performance separately.
