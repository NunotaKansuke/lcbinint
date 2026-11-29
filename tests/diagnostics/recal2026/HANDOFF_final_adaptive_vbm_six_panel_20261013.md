# Final adaptive kernel vs saved VBM: six-panel rerun

## Scope and provenance

Reran frozen kernel commit `a68bca9` at relative targets `1e-3` and `1e-4`, using saved VBM timings and `RelTol=1e-6` magnifications as the comparison reference. Every adaptive request starts at `nbin=16`. Caustic construction is outside timing; the identical-geometry cache is warmed before measured calls. Model construction, Python and I/O are also excluded.

The preserved corpus has 7,216 unique geometry/profile/epoch inputs and 14,432 target rows. The VBM joined table and input snapshot are from `experiments/seeded-boundary-events/evidence/holonomic/v2_vbm_pure_kernel_20260911/`. The old temporary raw JSON files were gone, but saved joined results remain. Four VBM reference spot checks reproduced; eight native adapter checks matched the frozen Python entry for magnification, map counts and stop state.

## Timing boundary

The native adaptive timer covers the full `LensModel::magnification` call with normal seeds, error estimate, refinement/selection and request-state teardown. Three warmups and five measured calls are used; report the median. Each measured call owns a new empty map/lattice state and starts at 16. The maximum is 512 per axis and the map budget is 1,000,000.

Relative tolerance must be converted to the absolute-flux API. The corrected initial `nbin=16` flux supplies that scale, without using VBM times or references. Its warmed execution cost was separately measured once per unique geometry/profile/epoch (3 warmups, 5 calls, median) and added to each target's adaptive time. The scale runner uses the same native library and cache policy. Scale measurement completed all 7,216 geometries in 605.9 s. The current native timing therefore includes this scale estimate; the saved VBM timing is historical and was not retimed. The older native baseline also excluded a duplicate point solve, so timing boundaries are not perfectly symmetric.

The scale step is a substantial part of the per-call cost: median scale time is 0.264 ms for uniform and 0.297 ms for linear limb darkening. It accounts for about 49% of combined time in all four target/profile groups. Median adaptive-only times are 0.299/0.376 ms (uniform `1e-3`/`1e-4`) and 0.328/0.432 ms (linear `1e-3`/`1e-4`).

The scale step was measured in a separate `LensModel::magnification` call, then added to a second adaptive call with a fresh `AdaptiveFluxRequest`. Thus the first call's `nbin=16` lattice is not reused. Recomputing the same `joined.tsv` ratios without that separate call gives `R=0.195, 0.272, 0.549, 2.059` in table order; adding it gives `0.104, 0.148, 0.287, 1.139`. The drop from about `2.06x` to `1.14x` for LD `1e-4` is therefore explained by this duplicated scale pass, not by a change in the frozen integration kernel. The one-call production comparison remains to be measured after relative tolerance normalization and the initial lattice share one request/cache. Do not present the adaptive-only figure as end-to-end until that path is implemented or the caller's actual reuse policy is established.

## Results

`R = t_VBM / t_current`; values above 1 favor the current kernel. Each target/profile group has 3,608 rows; 3,463 produced a finite flux and complete timing. The remaining 145 per group are initial-scale/map-budget exceptions and are retained in raw output. They also appear as exceptions in the adaptive campaign.

| Profile | Relative target | Median R, all-in | Median R, adaptive-only diagnostic | Median R, accepted and accurate | Current faster, all-in | Actual pass / finite | Accepted but over target | p95 relative error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1e-3 | 0.104 | 0.195 | 0.107 | 0% | 3349 / 3463 | 84 / 3264 | 7.56e-4 |
| Uniform | 1e-4 | 0.148 | 0.272 | 0.151 | 0% | 3256 / 3463 | 187 / 3261 | 1.17e-4 |
| Linear limb darkening | 1e-3 | 0.287 | 0.549 | 0.286 | 22.0% | 3377 / 3463 | 56 / 3264 | 5.93e-4 |
| Linear limb darkening | 1e-4 | 1.139 | 2.059 | 1.127 | 54.5% | 3296 / 3463 | 142 / 3262 | 9.79e-5 |

The all-finite median says uniform is about 9.6x slower at `1e-3` and 6.8x slower at `1e-4`; linear limb darkening is 3.5x slower at `1e-3`, while `1e-4` is about 1.14x faster. These are medians over the full coverage corpus, not an iid speed distribution. The `1e-4` uniform p95 is above target; all groups have maximum errors above target. The acceptance estimate is not a mathematical certificate. Counts and stop reasons are in `summary.json`; no failures or gates were discarded.

## Figures and files

The four PNG/PDF outputs retain the established six-panel map: q-rho, finite-source magnification-rho and finite-source magnification-q; top row median runtime ratio, bottom row p95 error against the saved `1e-6` VBM values. The 12x12 q-rho input grid has at least eight inputs per cell. The former hatch rule marked a whole cell if any row was unaccepted or over target; this marked 62--93 of 144 q-rho cells although 10--14% of individual rows triggered it. The final maps omit hatching; stop and false-accept counts remain in the table/raw data. The four final rendered PNGs were visually inspected after removing hatching.

Results are under `tests/diagnostics/results/recal2026/final-adaptive-vbm-six-panel-20261013/`: `raw.tsv`, `scale-cost.tsv`, `joined.tsv`, `summary.json`, `REPORT.md`, figures, shard inputs/outputs, `provenance.json` and logs. Rebuild the adaptive and scale shards with their respective campaign scripts, then run `final_adaptive_paper_report.py`. The frozen production source was not changed, and this work has not been committed or pushed.
