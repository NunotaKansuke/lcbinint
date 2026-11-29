# Contact proof cost: accepted and rejected changes

Baseline: immediately preceding triple_contact_uniform_optimization_20261025 (kernel.so, point-final, final-source.tar.gz). Preserve its source and binary identities; do not use the earlier seed/LD baseline for speed ratios.

## Accepted

- Test Bernstein exclusions before the physical disk screen. A Bernstein-excluded box needs no additional physical exclusion. Physical exclusion is still applied to unknown and unique-polynomial candidates, retaining the pole/spurious-root guard.
- Test the sign of unscaled first differences. Degree divided by chart width is positive, so it cannot change this exclusion sign. Construct radial/angular derivative scales only for the incumbent local Krawczyk test.
- In the physical Krawczyk proof, enclose the centre residual pair (F, F_t) using the existing Ray evaluator. A represented approximate inverse matrix may be built from the already enclosed full-box Jacobian; a second complete second-order jet at the centre is unnecessary. The full-box Jacobian and all inclusion/exclusion inequalities remain.
- Use dependent squares for interval values and second-order jets. Unlike multiplying independent copies of an interval straddling zero, x*x has exact lower bound zero there. The square jet uses the exact product-rule identities for radial, angular, mixed and second angular derivatives. Scalar and quad arithmetic retain the same mathematical function. Existing generic product-rule jets are preserved in test_physical.cpp as an independent promoted reference, checking all jet entries at centres and corners, plus extreme/subnormal square checks.
- Aggregate diagnostic counters over retained radius workspaces on frontier return rather than after every refinement. These counters never control convergence or refinement. Successful numerical values, error policy, cache retention and precision fallback are unaffected. Failed refinements now also report the work accumulated before their final return.

No error target, safety factor, refinement floor or precision-selection threshold is relaxed. Double/quad fallback and value/parameter-gradient separation are retained. No flux cache is added.

## Rejected trials

- Reuse globally found event positions to propose full-source image contraction disks, then split provably regular components away from the crossing remainder. This was sound and passed the trial accuracy checks; it helped a few near-grazing points, but ablation found extra preparation/domain costs and regressions across many other points. It is not enabled or retained in production code. Trial source files, domains-ablation.cpp/txt and paired-partial-domains-trial.json preserve the experiment. The unchanged original image-ball functions were extracted temporarily and restored; no image-ball theorem/constant was changed in the final code.
- An exact factorization gave a tighter shear-variation proposal in the disk test, but did not certify the broad contact fixture. The proposal was reverted.
- Try another physical proof immediately after a Krawczyk contraction, before tensor restriction and queueing. Extra proof cost gave no convincing gain over the simpler accepted changes. The trial was removed; original contraction/refinement logic remains.

The final speed and accuracy claims use only final builds, with the installed VBM Singlepoly, Multipoly and Nopoly routes compared separately. Raw failed/nonfinite comparator calls remain recorded.
