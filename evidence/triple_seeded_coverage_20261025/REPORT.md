# Triple seed construction, partial completeness, and caustic refusal reuse

Final numerical and regression checks: PASS. Speed gains are conditional; large-source uniform contact remains slower than VBM Singlepoly.

Checkout: `/rogue1_8/nunota/lcbinint/experiments/algebraic_boundary`, branch `experiment/algebraic_boundary`, base HEAD `50d5073e138329ea36beb5fcace504605096684a`. Existing unrelated dirty/JAX work is preserved. No commit, push, or new worktree was created.

Baseline: `../triple_pair_transport_20261025/final-source.tar.gz` and `kernel.so`, frozen here as `before-source.tar.gz` and `kernel-before.so`. Current source and binaries are hashed in `provenance.json` and `SHA256SUMS`.

## Implemented changes

1. The caustic tree now retains contained critical-point witnesses, supplementing the existing caustic-free clearance witness. A broad mapped critical disk is only reused if it is wholly inside the queried source disk; otherwise the critical roots are enclosed at the phase centre before storing an interior witness. Nearby queries can then reject the regular route without repeating winding/phase traversal. An exact repeated non-budget refusal is also memoized as an eligibility decision. A budget exhaustion is never memoized: retained tree construction must remain able to progress. None of these caches stores magnification.
2. Contact no longer requires a complete centre-image seed count before using any regular work. Point-image positions are proposals; each accepted full-source IFT disk proves one individual branch. Its stationary events are isolated using the existing source-boundary planner and matched to that disk. The global event search excludes only boxes proved wholly inside those supported components, keeps their certified events, and covers every remaining box. Thus missing centre seeds and images born at the source limb remain covered by the complement proof. Proposal positions are reused without claiming that their list is complete.
3. Component integration can retain a remainder with any valid even event count, rather than requiring exactly two remainder events and exactly two events per expected centre image. Every separated regular component still requires two owned events and disjoint full-source disks. All components share the incumbent adaptive controller and error estimate; values never execute parameter-derivative processing.
4. IFT self-mapping uses the exact rational quadratic remainder after cancellation of the centre Jacobian, while a separate derivative bound proves contraction. A dominant-pole inverse-disk fixed-point proof is an additional double-interval fallback for suitable faint branches. Both decline safely when they cannot prove a full-source disk. A supplied component disk also covers all initial source-phase arcs, avoiding repeated construction of the same seed proof.
5. Physical event derivatives reuse inverse lens distances and inverse powers directly. Boxes first test F and F_t; second derivatives are added only when exclusion fails. Local quad remains the existing fallback. No error tolerance or safety factor was loosened.

## Measurements

All timing uses the direct point kernel, CPU0, one numerical worker at a time, rtol=1e-3/1e-4 and atol=0, uniform and linear LD u=0.5. C++ steady_clock surrounds support/seed work and integration. Frame conversion, object construction, Python I/O, and process startup are outside this timer. The gradient audits use LightCurve only for correctness, never timing.

- Persistent exact contact/grazing stream: 64 conditions, 32 balanced pairs each, 4,096 evaluations. Median before/after ratio 1.132544, range 1.001930-1.336877, 64/64 condition medians above 1. This corresponds to about 12 percent less time at the median; small differences near 1 are not statistical speed guarantees.
- Persistent nearby-source stream: 36 conditions, 32 balanced pairs each, 2,304 evaluations. Median ratio 1.018681, range 0.983699-2.638944. The symmetric LD rtol=1e-4 condition reaches 2.638944x. Ordinary cases are not uniformly faster.
- Fresh prepared state for every evaluation: 36 conditions, 16 balanced pairs each, 1,152 evaluations over the same eight nearby coordinates twice. Median ratio 1.000856, range 0.969349-1.478901. The whole-matrix cold result is essentially unchanged; do not advertise the persistent-cache speedup as a universal cold-point gain. Library loading is warm, and constructor/destructor time is excluded on both sides.

`COMPARISON.md` contains all nine configurations, both profiles and tolerances, with VBM Singlepoly, Multipoly, and Nopoly measured anew. It uses the same eight distinct source coordinates after geometry warmup. The inter-engine rows are randomized-condition measurements, whereas incremental speed claims use alternating paired streams. A median of paired ratios is not the ratio of two separate medians, and different timing experiments must not be combined arithmetically.

Stage labels require care: the current prepared contact plan can perform the complete complement search, so its first stage now includes that work. Compare the sum of support stages 0 and 1 against the old sum, not stage 0 alone.

Large-source contact remains difficult. For rho=0.15 at the original contact fixture, no full-source IFT component is available; the plan still has one integration domain and the global event search remains dominant. Partial support is effective only where an individual component can actually be proved. Uniform-contact parity with Singlepoly is not achieved by this change.

## Validation and scientific limits

Native 17/17 and Debug 14/14 tests PASS. The physical test independently checks direct event-jet enclosures against promoted generic jets at 800 box corners. Added native regressions verify a nearby contained-caustic refusal, budget-limited tree progress, and a source-limb contact crossing with a changed event count while centre seeds are reused. Independent quad checks additionally pass 256 dominant-pole self-map/contraction boundary samples and 768 IFT-map boundary samples. These sampled checks supplement the interval/analytic construction; they are not a certificate for all possible triples.

All 576 current calls in the main matrix converge and pass both requested tolerance and reported error plus reference error. Additional 72 regular held-out values, 48 displaced contact values, 16 LD extreme values, 36 public/C++ point parity values, low-budget fail-closed behavior, and 40 finite-difference checks across both public parameter conventions PASS. Value-only calls report zero parameter-derivative evaluations.

The references are earlier tight full-support algebraic evaluations, so agreement is regression evidence within this implementation family, not independent physical truth. All three VBM methods are additionally compared. The same 16 Nopoly nonfinite calls at the original symmetric LD point remain in raw data. Other tested engines pass requested tolerance; VBM reported error sometimes underestimates discrepancy from the algebraic reference, which alone does not identify which engine is correct.

## Rejected experiments and development failures

Seed-first stationary boxes and physical-only replay of the old spatial partition were slower and are archived as `*-trial*`. Source-family attempts first tried uniformly unique event boxes and then a coarse unresolved frontier. Wide parameter enclosures, rectangle restrictions, and per-source reconstruction outweighed saved search work; those paths are not included in production. The canonical production source has no `event_family.hpp`.

An independent dominant-pole fixture initially refused to exercise the new method. It exposed an inverse-conjugation error in that prototype, corrected before final validation. The initial failure is retained in `dominant-proof-initial-failure.log`; prototype timing files before that correction are not final evidence. All accepted performance claims above come from the final frozen source after the correction.

## Reproduction

Use `/home/nunota/.miniconda3/envs/myenv/bin/python` from the checkout above. `verify-final.sh` builds the two direct kernels and runs final timing, held-out, public, budget, and gradient checks in sequence. Compiler scratch stays in this evidence directory. Build/test logs, raw input rows, references, complete commands, source snapshots, and hashes are retained alongside the reports. The reference and condition symlinks point to preserved earlier evidence directories.
