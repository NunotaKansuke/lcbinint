# Measured faster-of-Cartesian/Polar six-panel comparison

Four six-panel figures cover uniform and linear limb darkening at relative targets 1e-3 and 1e-4. For each geometry and target, the winner is the method with the lower median of three `cold_ms` measurements. `cold_ms` includes the indexed seed builder and adaptive integration; caustic geometry and center-image roots were prepared outside the timed region.

The winner is selected from measured timings only, without using the reference error. This is a retrospective per-case timing oracle, not a deployable run-time selector or a population-wide speed guarantee. The speed ratio is the freshly matched direct VBM time divided by the selected method's seed-inclusive median time; values above 1 favor the selected inverse-ray method. Lower panels show empirical error against the saved RelTol=1e-6 reference with the three adjudications applied.

The source corpus has 7216 geometries and 14432 target conditions. 312 geometries had an exception in at least one method. 0 geometries (0 target conditions) had no usable result from either method; these are listed in `exclusions.tsv`. All remaining finite winner rows are retained, including estimator rejections and actual-error failures.

| profile | target | valid / total | excluded | Cartesian wins | Polar wins | faster than VBM | median VBM / best | median best (ms) | reference pass | accepted | false accepts | p95 error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 0.001 | 3608/3608 | 0 | 2050 | 1558 | 15/3608 | 0.273x | 0.2429 | 3562/3608 | 3530/3608 | 44 | 0.0005155 |
| uniform | 0.0001 | 3608/3608 | 0 | 1900 | 1708 | 401/3608 | 0.413x | 0.2735 | 3502/3608 | 3548/3608 | 100 | 6.824e-05 |
| linear | 0.001 | 3608/3608 | 0 | 1998 | 1610 | 2202/3608 | 1.340x | 0.2660 | 3581/3608 | 3529/3608 | 26 | 0.000391 |
| linear | 0.0001 | 3608/3608 | 0 | 1896 | 1712 | 3221/3608 | 4.633x | 0.3037 | 3518/3608 | 3540/3608 | 82 | 6.228e-05 |

The q-rho coverage cohort was designed for parameter-space coverage, not as an iid speed sample. Per-cell maps mask cells with fewer than eight finite conditions. The data, exclusions, summary, and provenance are saved alongside the figures. Reproduce with:

`python tests/diagnostics/recal2026/fastest_cartesian_polar_six_panel_20261015.py --campaign /rogue1_8/nunota/lcbinint/tests/diagnostics/results/recal2026/angular-estimator-redesign-20261015/six-panel-full --output /rogue1_8/nunota/lcbinint/figures/recal2026/estimator-redesign-fastest-six-panel-20261015 --vbm-joined /rogue1_8/nunota/lcbinint/tests/diagnostics/results/recal2026/angular-estimator-redesign-20261015/six-panel-vbm/joined.tsv`
