# adaptive polar with radial quadrature selection (radial bins=4, angular panel ratio=64) vs saved VBM: six-panel comparison

The four six-panel figures compare adaptive polar with radial quadrature selection (radial bins=4, angular panel ratio=64) at relative targets 1e-3 and 1e-4 against the saved direct VBM kernel timings and independent RelTol=1e-6 values. Each panel is regenerated from the 7,216-row input and 14,432 native results in this directory.

Each timed evaluation uses one relative-tolerance request. Four radial discovery bins, initial angular panel ratio 64. The existing conservative angular controller, centre-seed and topology guards, solved physical source-limb roots and exact uniform radial primitive remain. Linear limb darkening uses endpoint-smoothed embedded Gauss-7/Kronrod-15 radial quadrature; after discovery consumes at least one eighth of the map budget, the validated retained Simpson rule preserves the lower per-column cost. Error estimates are empirical, not certified. Center image roots are computed before timing; caustic and seed geometry is built in an untimed warm call; three measured native calls provide each median. VBM times are retained from the previously measured warmed direct BinaryMag/BinaryMagDark calls and were not retimed here. The current C++ timer excludes Python and model setup; any binding-call overhead in the saved VBM times is retained.

The lower panels show actual relative difference from the saved VBM RelTol=1e-6 magnification, summarized as cell p95. They are not a mathematical error certificate. Rejected, inaccurate, and exceptional rows remain in joined.tsv and summary counts.

| profile | target | finite / rows | estimated accepted | actual pass | false accepts | median VBM / current | p95 relative error | median current ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|uniform|0.001|3608/3608|3607|3607|0|0.0745|1.841e-05|0.9198|
|uniform|0.0001|3608/3608|3607|3606|1|0.09813|1.293e-06|1.203|
|linear|0.001|3608/3608|3607|3607|0|0.359|1.991e-05|0.9965|
|linear|0.0001|3608/3608|3606|3604|2|1.103|7.749e-06|1.314|

The input cohort is a q-rho coverage corpus rather than an iid speed sample. The error estimator remains an empirical estimate, not a general mathematical guarantee.

Reproduce the native build with `cmake -S . -B build-adaptive-production -DCMAKE_BUILD_TYPE=Release -DLCBININT_BOUNDARY_SUPPORT_EXPERIMENTS=OFF -DLCBININT_BUILD_TESTS=OFF -DLCBININT_BUILD_PYTHON=ON -DLCBININT_ENABLE_JAX_FFI=OFF -DCMAKE_PREFIX_PATH=/home/nunota/.miniconda3/envs/myenv`, then `cmake --build build-adaptive-production -j2` and `python tests/diagnostics/recal2026/polar_error_model_report.py`. The script resumes complete 32-input shards, reruns incomplete shards, and renders from the saved inputs and native measurements.

The input q-rho design covers 144/144 cells with at least 8 input rows per cell. The rho axis now keeps its requested 3e-5 lower bound. The previous edge logic floored the observed minimum (~3.14e-5) to 1e-5, adding an unintended low-rho row and shifting the bins.
After excluding non-finite measurements, 144/144 q-rho cells meet the 8-row display threshold. The remaining gray q-rho cells are: none. Gray means masked for insufficient finite data, never zero.
The A_fs projections are not a fully sampled independent grid because A_fs is derived from the epoch geometry; the speed maps support 73/144 A_fs-rho cells and 87/144 A_fs-q cells.
q-rho cells whose p95 cross-code difference exceeds the requested target: uniform 0.001: 0/144 cells; uniform 0.0001: 0/144 cells; linear 0.001: 0/144 cells; linear 0.0001: 0/144 cells. These cell counts include both accepted and rejected rows; they are distinct from the individual false-accept counts in the table.

The lower panels show actual relative difference from the saved VBM RelTol=1e-6 values. They are a reference-agreement diagnostic, not a mathematical error certificate. The polar estimator is empirical; accepted rows, inaccurate accepts, rejected rows, and exceptions remain in `joined.tsv` and `summary.json`.

### Error-estimator audit

The reported polar indicator is an absolute magnification error estimate. For comparison with the saved reference's relative difference, this report uses `abs(indicator) / abs(adaptive polar magnification)`. The following coverage is measured against VBM RelTol=1e-6 on this finite corpus; it is not a proof or a guarantee for other inputs.

| profile | target | accepted | reference difference within estimate | coverage | p95(reference difference / estimate) | false accepts vs VBM | rejected |
|---|---:|---:|---:|---:|---:|---:|---:|
|uniform|0.001|3607|3605/3607|99.94455%|0.02107|0|1|
|uniform|0.0001|3607|3605/3607|99.94455%|0.01419|1|1|
|linear|0.001|3607|3598/3607|99.75049%|0.02391|0|1|
|linear|0.0001|3606|3589/3606|99.52856%|0.09465|2|2|

The 1e-4 target has three accepted rows whose saved-VBM relative difference exceeds the requested target; their IDs, estimated errors, and map counts are listed in `summary.json`. Five rows stopped at the one-million-map budget and remained unaccepted. The largest differences among those rejected rows are 12.3% (uniform) and 10.9% (linear limb darkening). They remain visible in the raw results and must not be read as tolerance-meeting outputs.
