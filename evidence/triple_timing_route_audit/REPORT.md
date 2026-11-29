# Audit: value-plus-gradient faster than value-only

## Finding

The reversal is reproducible with separate prepared states for each policy, alternating order, and fresh-state tests. The implementations take different quadrature routes: gradient value_mesh dispatches to normalized source-disk integration on these proved smooth cases, while value-only remains on the radial/angular integral. This is a total-route comparison, not the marginal cost of adding derivatives to the same primal kernel. Production code was not edited.

The previous benchmark shared one after-engine PreparedRegularSupport across value, strict and value_mesh modes. This can mix proof/preparation histories. The new experiment separates policies. That issue does not explain away the reversal: it persists after separation.

## Controlled dispatch ablation

Only the smooth-source dispatch is disabled in a diagnostic overlay. Component partition, production headers and source planning are otherwise retained. Each policy has its own prepared state. Six warmups plus 24 timed identical-source queries, alternating order, pinned CPU0, thread CPU medians in ms; all observations retained.

| Case | rtol | limb | Value | Gradient value_mesh | Gradient with source-disk dispatch disabled |
|---|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.0965 | 0.0876 | 0.2702 |
| regular | 0.001 | 0.5 | 0.0872 | 0.0757 | 0.3302 |
| regular | 0.0001 | 0 | 0.0979 | 0.1337 | 0.2445 |
| regular | 0.0001 | 0.5 | 0.1057 | 0.1349 | 0.3558 |
| far | 0.001 | 0 | 0.0364 | 0.0640 | 0.3568 |
| far | 0.001 | 0.5 | 0.0417 | 0.0671 | 0.6003 |
| far | 0.0001 | 0 | 0.0645 | 0.0794 | 0.4302 |
| far | 0.0001 | 0.5 | 0.0658 | 0.0727 | 0.6788 |

Turning off only this dispatch removes the reversal in all eight tested conditions. This supports the route explanation rather than a free/negative derivative cost. The value-only route has not received the new source-disk primal specialization.

## Separate-cache stage and cold measurements

A separate run records per-call CPU/wall times, support/integration wall breakdown, and eight fresh states per policy. Fresh timing includes state creation, lens preparation, support and integral; warm timing reuses lens preparation, still performs each integral. Absolute medians differ between these two runs; comparisons must stay within a paired run.

| Case | rtol | limb | Warm value CPU | Warm gradient CPU | Fresh value CPU | Fresh gradient CPU |
|---|---:|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.0733 | 0.0700 | 0.7651 | 0.7482 |
| regular | 0.001 | 0.5 | 0.0948 | 0.0866 | 0.7554 | 0.7119 |
| regular | 0.0001 | 0 | 0.0809 | 0.1122 | 0.7172 | 0.7452 |
| regular | 0.0001 | 0.5 | 0.1221 | 0.1598 | 0.7232 | 0.7483 |
| far | 0.001 | 0 | 0.0320 | 0.0556 | 0.6654 | 0.6811 |
| far | 0.001 | 0.5 | 0.0326 | 0.0552 | 0.6643 | 0.6994 |
| far | 0.0001 | 0 | 0.0470 | 0.0590 | 0.6688 | 0.6824 |
| far | 0.0001 | 0.5 | 0.0452 | 0.0536 | 0.6721 | 0.6819 |

The initial radial_only experiment disables both component partition and the source-disk route. It also removes the reversal but is not a single-dispatch causal test; use ablation.json for that test.

## Work and accuracy checks

At the regular source, the value route traverses 12 radial workspaces. The gradient route instead samples 24 source points times 4 images (96 image evaluations) at rtol=1e-3, without radial workspaces. These counters count different work and must not be compared as equal-cost nodes. Both support construction and integral are inside the timing boundary. These are direct point-integrator timings, not LightCurve or point-source shortcuts.

All eight physical conditions were checked against the same native value integral at atol=1e-10, rtol=1e-8. Both values agree within their estimated errors and requested value tolerances. Across these fixtures relative discrepancy against that tighter setting is at most 1.84e-6 for value-only and 7.58e-8 for value_mesh. This checks internal consistency, not independent physical certification or difficult-case derivative precision. Value_mesh remains explicitly gradient-precision unchecked; the strict default was not timed as the fast mode.

## Interpretation of previous overhead claims

The previous 30%-overhead figures measure a choice between two full algorithms. They do not establish that eight derivatives add at most 30% to the same value algorithm. The source-disk fast route is a remaining optimization opportunity for value-only, with a genuinely primal-only specialization needed to preserve value/gradient work isolation. No production implementation or default was changed during this audit.

## Reproduction

Compile stages.cpp against current production headers for stages.so. Compile with the overlay include path first for no-source-disk.so; the overlay differs by one disabled dispatch. Run run.py, then ablation.py with OPENBLAS_NUM_THREADS=1 and PYTHONDONTWRITEBYTECODE=1. Both scripts pin CPU0. Raw JSON includes every sample, routes, convergence, errors and work counts. Source/native hashes are recorded below.
