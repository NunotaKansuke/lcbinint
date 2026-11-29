# final adaptive Polar flood-fill (radial bins=4, angular ratio=256, independent angular checks and limb-boundary correction): 6-panel VBM comparison

The four figures each contain six panels (speed and relative-reference error across three parameter projections) for uniform/linear limb darkening at 1e-3/1e-4. They use the same 7,216 geometries and 14,432 conditions.

Polar and VBM were freshly timed on the same inputs and relative tolerances. Each engine had one untimed warm call and three timed calls; per-input medians are shown. The run used one pinned CPU and alternated engine order by 32-input shard. Polar's C++ timer excludes center-image root setup and caustic construction; VBM is timed through its direct Python binding call. VBM used RelTol equal to the requested target and Tol=1e-12, below the relative stopping threshold. The lower panels compare against saved RelTol=1e-6 references, replacing the three independently adjudicated biased references documented in `reference-adjudications.tsv`. These are empirical agreement diagnostics, not formal error bounds.

## Results by profile and requested tolerance

| profile | tolerance | n | Polar accepted | Polar ref diff pass | VBM ref diff pass | VBM/Polar median | both-pass median ratio | Polar p95 diff | VBM p95 diff | VBM max diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|uniform|0.001|3608|3608|3608|3607|0.129x|0.129x|2.081e-05|0.0001872|0.001332|
|uniform|0.0001|3608|3608|3608|3605|0.194x|0.194x|1.417e-06|1.823e-05|0.0003741|
|linear|0.001|3608|3608|3608|3586|0.581x|0.586x|2.214e-05|0.0004156|0.04557|
|linear|0.0001|3608|3608|3608|3594|2.020x|2.025x|7.736e-06|5.384e-05|0.03157|

The cohort was designed for q-rho coverage and is not an iid speed sample. Ratio >1 means Polar is faster. Failed, exceptional, rejected, and inaccurate rows remain in `joined.tsv` and the raw TSVs in the campaign directory. The estimator is empirical; `certified=false` and `complete_error_model=false` remain in the recorded provenance.

Reproduce with `/home/nunota/.miniconda3/envs/myenv/bin/python tests/diagnostics/recal2026/polar_matched_six_panel_20261015.py`.



`VBM/Polar median` is the median per-input runtime ratio at the same configured relative tolerance. `both-pass median ratio` restricts that ratio to inputs where both methods' results are within the requested tolerance of the saved/adjudicated reference. The six panels show Polar's reference difference; this table also audits VBM's measured result.

VBM reference-difference failures are retained: uniform 1e-3 has 1, uniform 1e-4 has 3, linear LD 1e-3 has 22, and linear LD 1e-4 has 14. Thus the all-input speed ratio compares equal configured tolerances, not identical achieved accuracy. For LD 1e-3 Polar is slower by the median ratio even on the both-pass subset; for LD 1e-4 its median advantage is about 2x. The reference is a high-accuracy cross-code comparator with three independent corrections, not a mathematical certificate for every row. Full per-group values are in `vbm_accuracy.tsv`.
