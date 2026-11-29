# Triple contact work reuse and exclusion short circuit

Status: final verification PASS. Contact speed improvement is modest; uniform-source contact remains slower than VBM Singlepoly.

Canonical checkout: `/rogue1_8/nunota/lcbinint/experiments/algebraic_boundary`, branch `experiment/algebraic_boundary`, base HEAD `50d5073e138329ea36beb5fcace504605096684a`. The checkout already contains unrelated dirty/JAX work, which is preserved.

Baseline: `../triple_contact_proof_optimization_20261025/final-source.tar.gz` and `kernel.so`, copied here as `before-source.tar.gz` and `kernel-before.so`. Both sides use the same point inputs, atol=0, rtol=1e-3/1e-4, uniform and linear LD u=0.5, double normally with existing local quad fallback. Final timings use CPU0, one worker at a time, C++ steady_clock around support construction and numerical integration. No light-curve API is timed. Geometry warmup is explicit; fresh coordinates and persistent paired streams are reported separately.

## Changes under validation

- Stop scalar angular Newton correction when the retained centre's next step is already below the existing endpoint budget. The old interval inclusion/bracketing proof still decides acceptance.
- In broad event boxes, inspect Bernstein coefficient signs only until a common strict sign becomes impossible. Exact comparisons of interval endpoints also handle subnormal first differences without underflow in subtraction. Local boxes retain full hull/Jacobian inclusion proofs.
- Exclude empty event boxes before constructing restrictions around covered rectangles. Keep the polynomial proof when it is needed later in that same node.
- Prepare source/lens distances once per event plan and reuse distances from each box centre in both physical exclusion passes. These are geometry data, not cached flux results.

## Rejected experiments

`root-pair-polynomial-trial.hpp` and `angular-polynomial-trial.hpp` generalize binary m,v root pair correction to the sextic. `root-pair-rational-trial.hpp` and `angular-rational-trial.hpp` instead evaluate exact even/odd rational boundary arithmetic, avoiding subtraction of close endpoint values. Both retain the original physical interval proof. Their 36-condition stage matrices passed requested and reported error checks, but median speed ratios were 0.977 and 0.985 respectively: additional seed arithmetic outweighed the saved scalar work. Neither root-pair implementation is on the final production path. The archived code is exploratory, not a supported API.

Individual stage measurements (`stages-*.json`) are screening results with sixteen paired evaluations per condition, not final speed claims. The paired contact stream and final comparison below determine the accepted scope.

## Reproduction

Run from the canonical checkout using `/home/nunota/.miniconda3/envs/myenv/bin/python`. Compiler scratch lives in this evidence directory. Build/test commands and final hashes are recorded alongside the results. `kernel-build.sh` and `build-point.sh` build direct point kernels; `run.py`, `summarize.py`, `paired_stream.py`, `paired_contact_stream.py`, `stages.py`, `paired_grazing.py`, and `make_report.py` produce the timing/accuracy matrices. `heldout.py`, `contact_heldout.py`, `ld_extremes.py`, `audit_public.py`, and `check_budget.py` check current native output against earlier tight full-support references and route contracts. Those references share the algebraic implementation family; agreement is regression evidence, not independent proof of correctness. VBM Singlepoly, Multipoly, Nopoly are additionally reported without assuming any one engine is truth. Known Nopoly symmetric-source nonfinite outputs remain in raw results.

## Final measurements and limits

Native tests: 17/17 PASS. Debug standalone tests: 14/14 PASS. The main matrix contains 576 current algebraic calls, all converged and within both requested tolerance and reported error plus reference error. The unchanged Nopoly symmetric-source LD failure accounts for 16 retained nonfinite calls; other engines have no failed requested-tolerance checks in this matrix. VBM reported error can underestimate discrepancy from the algebraic reference (see `above_reported_error`); this alone does not establish which solver is correct.

Persistent paired ordinary/nearby-source stream: 36 conditions x 32 pairs = 1,152 pairs (2,304 evaluations), median before/after ratio 1.027149. Individual ratios range 0.962439 to 1.048297. Ordinary-source improvements are not uniform: for example regular uniform rtol=1e-4 ratio is 0.962439 and regular LD rtol=1e-4 is 0.979169. Do not claim universal speedup.

Persistent paired exact contact/grazing stream: 64 conditions x 32 pairs = 2,048 pairs (4,096 evaluations). Median ratio 1.031788; range 1.005414 to 1.052857; 64/64 condition medians are faster. Every call passed requested and reported error checks. This is about 3 percent improvement against the immediately previous implementation, not a major acceleration.

Additional checks: 72 regular held-out values, 48 displaced contact values, 16 LD extreme values, 36 public point/C++ parity values, low-budget fail-closed contract, and 40 central finite-difference checks across VBM and lcbinint parameter conventions all PASS. Value-only calls retain zero parameter-derivative evaluations. LightCurve is used only for gradient correctness checks, never performance timing.

See [COMPARISON.md](COMPARISON.md) for all nine geometries, both tolerances and profiles, and all three VBM methods. The main timing table uses eight distinct nearby source coordinates per condition after geometry warmup; each engine is measured independently in randomized condition order. Small inter-engine differences are subject to host noise, so use persistent paired streams for incremental speed claims. The absolute timings in the table and stage timer medians are separate experiments and should not be combined arithmetically.

The dominant remaining contact cost is global two-dimensional radial/angular event coverage. In the final stage experiment, contact uniform rtol=1e-4 spends about 1.29 ms in global event discovery and 0.78 ms in integration. Binary's cheap one-dimensional support polynomial route is not yet replicated by the triple global planner. Merely generalizing the root-pair Newton step does not remove that fixed cost, as the rejected trials demonstrate. A future change must replace/reuse the global coverage work while preserving event completeness; cached flux values or relaxed tolerances would not solve this requirement.

VBM annuli are retained in summary.json: regular LD uses one annulus at both tolerances; contact LD uses 18-22 at rtol=1e-3 and 40-58 at rtol=1e-4. Thus the large LD contact difference corresponds to different real numerical workloads, not silently skipping the requested LD profile.
