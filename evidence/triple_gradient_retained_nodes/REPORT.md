# Triple gradient: retained work and chart cost

The added-cost target of 30% is **not met**. This phase lowers gradient-call time without changing the value tolerance or adding derivative-error refinement. Default gradients remain finite/usable, not individually error-certified.

## Accepted implementation

- Carry each successful angular endpoint and its radial velocity into the next radial sample, when nearer than the retained primal seed. Match arcs modulo 2pi; retain orientation, membership and overlap guards. Failed samples do not advance this anchor. Existing local topology/quad repairs remain.
- Bound whole-arc concavity using minimum pole distances and bounds on g', g''. If phi is strictly concave there is no positive interior minimum, so omit the 32-sample complex-minimum search. The regression independently checks curvature at 33 locations on qualifying random arcs.
- Use 24 rather than 32 Gaussian nodes at the common radial replay level; retain higher orders at higher primal levels. Add independent quadrature moment checks through degree 47.
- In the LD hyperbolic chart use 12 nodes in interior cells, retaining 16 at physical square-root ends. Uniform angular reductions failed and were rejected.
- Ordinary value code is unchanged; all 86 traced primal magnifications are bitwise identical to the previous accepted implementation. No useful value-only code change was established in this phase.

## Matched point-integrator timing

Same two caustic-contact/large disks as the prior phase, masses [.72,.20,.08], lenses [0,1,-.4+.6i], U/linear LD=.5, atol=0 and rtol=1e-3/1e-4. Each library owns its PreparedRegularSupport. CPU 0, thread CPU time, 4 warm + 24 rotated/reversed timed calls, three repetitions; clock frequency is uncontrolled. Preparation and integration are both timed; builds, I/O and Python imports are excluded. Every gradient call is checked against saved converged physical finite differences. Reductions below are medians of the three paired ratios; absolute times are separately the medians of three run medians, so their ratios need not exactly match.

| case | limb | rtol | value ms | old gradient ms | new gradient ms | gradient time reduction | new added cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| contact | 0.0 | 0.001 | 0.481 | 1.334 | 1.171 | 12.4% | +143.2% |
| contact | 0.0 | 0.0001 | 0.617 | 1.461 | 1.366 | 6.5% | +121.6% |
| contact | 0.5 | 0.001 | 0.642 | 3.655 | 3.057 | 16.4% | +384.9% |
| contact | 0.5 | 0.0001 | 0.731 | 3.623 | 3.241 | 11.9% | +333.5% |
| large_contact | 0.0 | 0.001 | 0.558 | 1.861 | 1.724 | 8.0% | +209.1% |
| large_contact | 0.0 | 0.0001 | 0.639 | 1.895 | 1.727 | 9.9% | +164.6% |
| large_contact | 0.5 | 0.001 | 0.878 | 6.678 | 5.946 | 11.6% | +577.1% |
| large_contact | 0.5 | 0.0001 | 1.327 | 7.071 | 6.270 | 10.2% | +372.4% |

The principal remaining issue is the derivative replay's new radial/angular samples: carrying roots removes repeated solving work but does not yet eliminate this separate quadrature. An additional-cost target below 30% requires substantially more reuse than these changes achieve. The earlier raw call counts establish extra work, not a proof of CPU attribution.

## Correctness

- 86 conditions / 688 canonical components against the prior converged strict reference, unchanged criterion abs(delta) <= 1e-4 + 2e-4*abs(reference). Maximum budget ratio: 0.9079987122629677. Includes 14 source disks, uniform/LD=.5 and additional LD=.1,.9,1.
- 14 selected canonical components / 28 step pairs against saved independently converged value finite differences. The value implementation is unchanged, so only the analytic gradients are reevaluated; raw plus/minus values are retained in the preceding phase.
- Current native point API: 88 physical-gradient comparisons pass, including all 11 physical parameters across the eight benchmark configurations.
- Current native CTest: 22/22 pass; value-only isolation remains tested.

## Rejected experiments and timing correction

`retained-material.json` passes 70/86; `retained-fixed.json` passes 67/86. Simply replaying the primal nodes is not accurate enough at several contacts. Angular order 8 passes 78/86; uniform angular order 12 with concavity passes 83/86. A hybrid uniform first-kind/primal-node rule with the existing difficult-interval charts passes 79/86 (`hybrid-uniform.json`); it too was rejected and the validated carried-anchor implementation restored. Retain these negative results; no error thresholds were relaxed.

Initial same-process comparisons were contaminated by GNU-unique local static quadrature tables shared between DSOs whose switch/table definitions differed. Inserting the order-24 table made that interference observable: old-library parameter evaluation counts changed. Only **isolated-final-1/2/3.json** support this report's performance claims. `paired-*`, `benchmark-fast-chart.json` and other non-isolated timings are exploratory and must not be used for speed claims. `isolated-order24.json` and `isolated-concave-angular12.json` use proper isolation but concern intermediate candidates.

`paired.py` now uses dlmopen(LM_ID_NEWLM) per library. Standalone-vs-isolated baseline checks match all work counters and numerical outputs to at most 2.24e-14 absolute difference (`loader-check.json`); paired primal values are bitwise identical. The previous phase's historical timings have not been re-audited here.

`profile.json` uses wall clocks inside CPU-time measurements on a preempted host. Its stage times are unsuitable for CPU attribution and are not used in this report; call counts alone remain diagnostic. The complex reciprocal micro-optimization gave little benefit and was reverted.

## Reproduction

From this checkout, build with the compile command in provenance.json. Run `check_saved.py carried-anchor.so RESULT.json`, `paired.py carried-anchor.so RESULT.json`, and `check_physical.py` using the myenv Python. Saved strict/FD inputs live in evidence/triple_gradient_shape_replay and evidence/triple_ld_local_precision; this phase does not rerun those unchanged high-accuracy values. `accepted-source`, source hashes, raw per-call timings and negative results are retained. No commit or push was made.
