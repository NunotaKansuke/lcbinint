# Triple LD and seed/proof fixed-cost reduction

Baseline is the final implementation from `../triple_work_reduction_20261024/` (point73 / its kernel.so). Direct point integration only, not LightCurve timing. Final implementation is point81 and the final native build. No production backend default, requested tolerance, quadrature safety factor, or image-coverage requirement changed.

## Findings and retained implementation

**VBM's regular LD work is small because it uses one annulus.** In this matrix the regular and far fixtures have annuli=[1] for Singlepoly, Multipoly and Nopoly, at both requested relative tolerances. Their uniform and LD times can therefore be close. Coefficients, call signatures and relative-only settings are unchanged from the preceding VBM audit. These are observed fixture results, not a claim that all LD calculations can use one annulus.

**Seed construction repeated an unnecessary global solve.** PreparedRegularSupport previously called the native degree-ten image solver for every source query. It now retains image positions as proposals. The independently certified caustic count supplies N; at a new source, Newton continuation followed by N disjoint point-source IFT balls certifies the proposals. Failure goes to the existing native solver before boundary quadrature begins. Geometry changes invalidate the seed bank. No flux, final source-boundary plan, or integral result is cached. In each of the measured fresh regular/planet/far stage workloads, all 16 source calls reuse certified seeds and perform zero new native image solves after warmup.

**Repeated proof preparation and scalar work were removed.** A physical Ray object prepares radius, primary term, source, masses and lenses once per quadrature radius. Newton steps and endpoint interval proofs reuse it. Image-ball proofs retain pole distances across trial-radius iterations. Ordinary reciprocal-conjugate evaluations use one real reciprocal with the existing scaled complex division as fallback at extreme magnitudes. Independent promoted tests cover ordinary, very large and very small distances. A duplicate pre-occupancy endpoint-budget loop was removed. Parameter derivative sampling remains absent from the value path.

**The larger LD gain comes from image-component quadrature.** Radial overlap of distinct images was forcing otherwise smooth components through subdivided mixed panels. A complete caustic-free support plan already has full-source IFT balls for some images. When every image has exactly two certified stationary events, there are no omitted bounded components, and every event enclosure classifies strictly inside/outside the disjoint balls, the integrator partitions those image domains before evaluating any quadrature nodes. Remaining unbounded-by-IFT images must together have exactly two events (one remaining component), or no events when all N images have certified balls. Unsupported or ambiguous configurations retain the original path.

An IFT contraction ball has one solution for every source in the disk, and its boundary contains no image of that disk. Inclusion/exclusion masks therefore introduce no extra image boundary. Event classification uses the centre and widths of the **certified R/t rectangle**, not an unconstrained Newton proposal, and includes roundoff guards. Each image then uses the existing isolated endpoint-weighted Fejer rule. All panels share one adaptive error controller and the source's coefficient cache; each domain has a correctly identified radius cache. h-refinement retains parents and samples as before. This is actual LD integration, not a one-annulus or point-source approximation. Profile weights, factor-two safety, detail floor and final requested tolerance are preserved. Gradients and strict references retain their separate incumbent error routes. The new component partition currently targets LD only.

Public diagnostic `component_domains` reports the selected domain count (1 for the original whole-image path). The regular fixture uses four domains at both requested tolerances. Its original-point LD sample count at rtol=1e-4 falls from 306 to 60.

## Matched performance

Same installed VBM 5.5 binary, direct numerical calls and C++ steady_clock timer for all engines. CPU affinity 0; sequential calls, one thread. Geometry warmup excluded; source support discovery included. Python/ctypes dispatch, object creation, frame transformation and SetLensGeometry are outside timing. Every flux is recomputed. Absolute tolerance zero; relative tolerance 1e-3/1e-4; uniform and linear coefficient u=0.5. Each numerical worker loads only one algebraic implementation; VBM's static scratch is not called concurrently.

`COMPARISON.md` gives all 36 configurations with Singlepoly, Multipoly and Nopoly. Main-matrix rows are medians over eight distinct source coordinates. Eight repeated original-point calls are saved separately. Different condition processes are deterministically shuffled. There are 3,072 measured main-matrix calls including before/current and diagnostic controls.

A separate persistent-process test alternates before/after order at identical coordinates, retaining warm geometry in both workers. Four cycles of eight coordinates give 32 pairs per condition, 1,152 pairs in total. All 36 paired condition medians improve; the overall median ratio is **1.030**, range **1.007–3.137**. The gain is concentrated in eligible LD and seed-heavy cases, not a universal threefold speedup. Short main-matrix timings have visible host noise; all samples, including apparent regressions, are retained.

Selected paired before/current medians (milliseconds):

| Fixture | rtol | Profile | Before | Current | Median within-pair speed ratio |
|---|---:|---|---:|---:|---:|
| regular | 1e-3 | LD 0.5 | 0.345 | 0.157 | 2.23 |
| regular | 1e-4 | LD 0.5 | 0.547 | 0.179 | 3.14 |
| planet | 1e-4 | LD 0.5 | 0.243 | 0.183 | 1.33 |
| far | 1e-4 | LD 0.5 | 0.106 | 0.094 | 1.14 |

Matched stage instrumentation, rtol=1e-4 and LD 0.5 (16 fresh calls, microseconds; medians of each stage need not sum exactly to total medians):

| Fixture | Seed + regular proof before/current | Flux integration before/current | Current domains |
|---|---:|---:|---:|
| regular | 72.9 / 55.5 | 428.1 / 113.4 | 4 |
| planet | 179.0 / 109.2 | 104.7 / 100.7 | 1 |
| far | 50.6 / 38.4 | 58.3 / 58.7 | 1 |

The main VBM matrix, rtol=1e-4, milliseconds:

| Fixture | Profile | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---|---:|---:|---:|---:|
| regular | uniform | 0.236 | 0.182 | 0.262 | 0.448 |
| regular | LD 0.5 | 0.136 | 0.185 | 0.266 | 0.447 |
| planet | LD 0.5 | 0.159 | 0.429 | 0.537 | 1.201 |
| far | LD 0.5 | 0.081 | 0.181 | 0.276 | 0.334 |
| contact | uniform | 1.983 | 0.866 | 1.243 | 2.939 |
| contact | LD 0.5 | 2.619 | 44.368 | 58.494 | 133.972 |

The regular LD result is now comparable to or faster than Singlepoly in the measured workload; the absolute value varies across these experiments (about 0.14–0.18 ms). LD can also be faster than this implementation's uniform path because the new decomposition is currently selected for LD. Uniform-source contact remains roughly 2.3x slower than Singlepoly. Crossing/contact geometry generally cannot use this regular decomposition; full event discovery remains a substantial fixed cost there.

The additional 64-condition near-grazing study has median before/current speed ratio 0.987, range 0.770–1.312. It provides no evidence of a broad contact speed improvement in this iteration. No slow conditions were removed. Twelve near-grazing points are on both sides of six smooth caustic contacts; exactly degenerate tangency remains outside certification.

## Accuracy, coverage and derivatives

- Debug **14/14** and final full native **17/17** pass. Native tests exercise 117 prepared plans, 118 winding counts (10 with more than four images, maximum ten), 450 independent quad motion checks and 48 strict relative-value comparisons.
- New tests check nearby-source seed reuse without another native solve, invalidation on geometry change, inclusion masking of radially overlapping components, correct component-cache identity, four-domain integration, reduced LD work and value/error agreement with the original whole-domain integration.
- Geometry tests compare the fast reciprocal and extreme-range fallback against promoted arithmetic and retain independent physical-map and parameter/radial/angular finite-difference checks. A speculative root-slope predictor was tried and removed; the final code adds no parameter derivative work to values.
- Main matrix: current algebraic **576/576 finite and converged**, all within requested tolerance and reported error plus strict-reference error. All 162 unique source/profile references converge at rtol=1e-8, atol=0, maximum_refinements=1024. Maximum measured relative discrepancy is 4.335e-4 at request 1e-3 and 4.653e-6 at request 1e-4.
- Persistent-process pairs: all **2,304** measured before/current calls pass both requested and reported-error comparisons. Stage calls apply the same checks.
- Held-out LD campaign: 12 new source/radius configurations, coefficients 0.5 and 1, two tolerances: **48/48** pass against 24 newly computed strict references. All 48 use four component domains; maximum relative discrepancy 6.913e-8. Exact inputs and outputs are in heldout.json.
- Additional contact/near-grazing conditions: **64/64** pass against 32 preserved strict references, including reported errors. Extra LD coefficients 0.2 and 1: **16/16** pass against eight strict full-support references, including contact and large-source fixtures.
- Public API **36/36** passes. Value parameter-DP counts are zero; event budget 1 still fails closed. Both public parameter conventions pass 10 gradient parameters at two finite-difference steps (40 comparisons). No LightCurve timing claim is made.
- Singlepoly and Multipoly have no requested-accuracy failures in their matrices/controls. The installed Nopoly binary reproduces the known **16 nonfinite** original-point symmetric LD calls. They remain failures, not fast successful evaluations. Nearby fresh-coordinate Nopoly calls are finite and pass the requested error checks.

Flux errors remain estimates, not universal enclosure bounds. Strict algebraic references share angular/root machinery with the optimized algebraic implementation; VBM provides a separate algorithmic comparison. Existing interval/physical-map tests and native global-support comparisons complement the reference results. These bounded measurements do not constitute production-wide certification.

## Reproduction and provenance

`kernel-build.sh`, `kernel.cpp`: native installed-binary shim and stage counters. `run.py` and `summarize.py`: full method matrix and per-source actual error checks. `paired_stream.py`: balanced before/current measurements. `stages.py`: seed/proof/global discovery/flux split and seed/domain counters. `heldout.py`, `paired_grazing.py`, `ld_extremes.py`: additional validation. `make_report.py` produces the comparison table and paired summaries. references/ links to the preserved preceding reference set. baseline-src/ holds the pre-change source closure. final-source.tar.gz and provenance.json record final source and binary identities.

Intermediate seed77 and component80 measurements are preserved under trial77/ and trial80/. Starting ordinary LD panels at the smallest radial rule did not reduce work reliably and was reverted. The root-slope predictor was also discarded. Final measurements use the certified-rectangle classification and guarded disjointness check. No commit/push, new worktree, or production-default change was made.
