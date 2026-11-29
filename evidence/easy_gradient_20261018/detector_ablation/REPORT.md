# Origin and isolation of easy-epoch derivative overhead

2026-10-18, experiment/algebraic_boundary, HEAD e740210b plus existing dirty optimizations. Production source was not changed during this investigation.

## Historical origin

The previous preparation-inclusive 1.230 aggregate ratio is documented in evidence/holonomic/fused_gradient_followup/README.md; LD alone was 1.297 and excluding seed preparation the aggregate was 1.343. These are historical measurements on 7216 inputs, not current same-workload timings.

Commit 1d6984f7 (Adopt geometry-regularized algebraic boundary gradients) explicitly invokes build_geometry_overlay.py in build_api_overlay.py and makes geometry detection/regularized replay the default compiled derivative lane. The overlay inserts detect after the incumbent fused integration and invokes extra integration only when pairs are found. This predates API unification and namespace cleanup. Its geometry-screen report already records ordinary runtime 47.71 -> 59.97 ms against the original gradient algorithm. Commit 40e66e51 later adds conditional edge-contact retries. These are deliberate algorithm additions, not evidence of accidentally selecting the old image-boundary integral during a merge.

The cleanup script adopts generated api-include headers and renames them. The saved generated source and HEAD agree after renaming for 32/50 adopted headers, including seeded_radial_frontier.hpp, fused_geometry_screen.hpp, geometry.hpp and fused_gaussian.hpp. Remaining differences in adoption.diff include removal of unused standalone/prepared solver dependencies, parameter-tangent extraction and comment cleanup. This does not establish every historical implementation equivalent, but the costly detector is directly traceable before consolidation.

## Controlled ablation

Only profiling-source copies in this directory are altered: detector returns an empty complete result immediately, bypassing both the proof and its geometry corrections. This is intentionally unsafe as a general replacement; no derivative correctness claim is made for it. Current production library and its normal build are unchanged.

Both binaries use the same current source, inputs, compiler flags and pinned CPU. Each runs three repetitions. The table uses the third repetition and the fixed 37-epoch baseline mechanism mask (no extra replay, geometry integral or regular retry). Timers are native, including the current selector/adapter; these are not public whole-curve medians.

| Simple integral epochs | Detector enabled | Detector omitted |
|---|---:|---:|
| Count |37|37|
| Value ms |6.2998|6.2994|
| Fused gradient ms |13.6309|8.3666|
| Detection ms |5.0517|0.0007|
| Nodes |2071|2071|
| Gradient/value ratio |2.164|1.328|

This directly isolates the dominant overhead: checking whether an integral epoch needs difficult-geometry treatment can itself be expensive. It does not show the original derivative arithmetic became globally twice as expensive. Point/hex epochs bypass this detector; native hex gradient time is 8.658 ms enabled and 8.796 ms omitted (run variation), with 4602 nodes in both.

Residual derivative cost remains even without detection (~33% in this group); the historical 20% aggregate is neither the same workload nor a universal limit. Disabling detection also changes the difficult 10 epochs and removes required corrective work, so that speed must not be presented as a validated replacement.

## Implication

The desired design is still feasible in principle: preserve the incumbent fused result and mesh, use already available geometry information for a cheaper sufficient exclusion proof, escalate only inconclusive neighborhoods, and retain the current detector/replay for difficult cases. The remaining engineering problem is a cheaper adequate difficulty certificate, not reverting to a different integrator. There is no demonstrated zero-cost classifier or guarantee of returning to 1.2x on every integral epoch.

Files: results.json, enabled.txt, omitted.txt, analyze.py, build.sh/link.sh, diagnostic driver.cpp/include, adoption-check.json and adoption.diff. The initial build link error was resolved by explicitly including the inline screen-stats definition in the diagnostic driver and linking the copied fused object without the normal fused archive. Reproduce from repository root using the compile commands in build.sh, then link.sh; run native_profile against ../notebook-geometry.txt, then analyze.py. No commit/push performed.
