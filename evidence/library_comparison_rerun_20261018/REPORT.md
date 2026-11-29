# Five-library light-curve API rerun

All measurements are newly executed. Historical arrays/timings are not reused. Inputs are the preserved 12 cases (3,317 epochs), including near_limb_contact_117.

One CPU core, float64, common atol=rtol=1e-3 where exposed. MicroJAX CPU exposes fixed settings. Official VBM 5.6.1 is value-only; autodiff-vbm vendors VBM 5.5. Those implementations are related, not independent references.

One fresh process per case/library. First-call compilation is separate from the median of three synchronized steady calls. The curve object is reused within a shard; target-geometry preparation is therefore excluded from steady calls when cached. The lcbinint public default is algebraic_boundary, using the explicit build-route-unified native binary and the cleaned Python source. JAX libraries use jacfwd(has_aux=True) for the full output-by-seven-parameter Jacobian. All derivatives are mapped to log_s, log_q, u0, alpha_rad, log_rho, log_tE, t0.

| Library / phase | Cases | Epochs | Sum of steady medians, ms | First-call sum, ms |
|---|---:|---:|---:|---:|
| vbm / value | 12/12 | 3317 | 1510.682 | 1508.988 |
| microlux / value | 12/12 | 3317 | 5660.417 | 268146.221 |
| microlux / value_plus_gradient | 12/12 | 3317 | 28194.557 | 361653.559 |
| microjax / value | 12/12 | 3317 | 3000.443 | 140838.898 |
| microjax / value_plus_gradient | 12/12 | 3317 | 8635.634 | 275698.493 |
| autodiff_vbm / value | 12/12 | 3317 | 830.129 | 1536.417 |
| autodiff_vbm / value_plus_gradient | 12/12 | 3317 | 1221.100 | 2482.620 |
| lcbinint / value | 12/12 | 3317 | 695.421 | 739.995 |
| lcbinint / value_plus_gradient | 12/12 | 3317 | 2679.492 | 2719.088 |

These are selected-case aggregate times, not a universal speed ranking. Compare only columns with identical complete coverage. Construction/import are outside timers. Unlike the historical shared-process benchmark, each case has its own cold JAX compilation.

## Per-case steady time (value / value+gradient, ms)

| Case | N | VBM | MicroLUX | MicroJAX | autodiff-vbm | lcbinint |
|---|---:|---:|---:|---:|---:|---:|
| ordinary_point | 401 | 0.384 | 9.533 / 45.998 | 4.736 / 21.088 | 0.326 / 0.410 | 0.432 / 0.660 |
| wide_caustic | 401 | 8.951 | 98.801 / 462.004 | 92.215 / 288.129 | 8.587 / 12.028 | 9.729 / 14.713 |
| resonant_uniform | 401 | 25.707 | 195.018 / 924.033 | 323.459 / 869.783 | 22.875 / 34.171 | 34.240 / 53.595 |
| broad_source_uniform | 401 | 31.420 | 312.075 / 1193.079 | 515.065 / 1572.875 | 30.113 / 41.436 | 148.193 / 393.149 |
| large_source_uniform | 401 | 18.821 | 192.768 / 853.335 | 544.260 / 1802.759 | 17.681 / 24.035 | 141.258 / 266.188 |
| large_source_ld09 | 401 | 753.222 | 1197.856 / 6741.743 | 550.463 / 1494.406 | 186.801 / 269.496 | 151.859 / 295.932 |
| notebook_alpha180 | 401 | 33.076 | 1906.599 / 8973.840 | 219.466 / 576.932 | 25.547 / 39.148 | 16.653 / 33.484 |
| large_source_ld05_user | 401 | 575.629 | 1204.588 / 6782.706 | 550.836 / 1492.193 | 173.175 / 246.256 | 151.792 / 294.598 |
| near_limb_contact_117 | 27 | 24.104 | 167.747 / 680.377 | 44.262 / 115.391 | 345.470 / 526.692 | 11.365 / 30.291 |
| near_double_root | 30 | 34.021 | 225.288 / 862.215 | 46.936 / 116.802 | 14.454 / 20.358 | 17.756 / 47.480 |
| stratified_00 | 27 | 3.780 | 47.578 / 136.828 | 77.275 / 211.416 | 3.603 / 4.772 | 9.916 / 1247.031 |
| stratified_02 | 25 | 1.568 | 102.565 / 538.400 | 31.469 / 73.861 | 1.496 / 2.298 | 2.228 / 2.373 |

## Diagnostics and limits

Finite outputs, numerical convergence, seed support and gradient-valid flags are distinct. Full status counts and value/gradient consistency are in summary.json; per-epoch arrays are in merged_raw/. Cross-library consensus deviations do not certify correctness. VBM and autodiff-vbm form one family in the value consensus.

Failed or bounded tasks: 0. All tasks retain task.json, worker.log, metadata.json and raw arrays where available. Warnings (including MicroLUX capacity warnings) remain in worker.log. A missing phase is not silently excluded from an overall speed claim.

The extra stratified_09 diagnostic is outside the original 12-case cohort and is not mixed into these totals. No solver tolerances, native implementations or external-library source files were changed by this measurement.

Reproduce/resume: run coordinator.py in this directory with the existing myenv Python. It verifies input/runner/lcbinint hashes and skips persisted completed tasks. manifest.json records the one-worker, 900-second and monitored 8-GiB RSS limits. status.json records coordinator/worker PIDs and progress.

## Coverage and identity validation

All 60 tasks and 108 API phases completed. Each library covers the same 3,317 epochs; all shard input hashes agree within each case. Native/Python identities remained fixed, and external source/native hashes were checked. All lcbinint epochs used the intended point/hex/seeded-frontier backend. Numerical finite counts below are observations, not precision certification.

| Library | Finite values | Finite gradient-mode values | Finite gradient components |
|---|---:|---:|---:|
| vbm | 3317/3317 | not available | not available |
| microlux | 3317/3317 | 3317/3317 | 23219/23219 |
| microjax | 3315/3317 | 3315/3317 | 23219/23219 |
| autodiff_vbm | 3317/3317 | 3317/3317 | 23219/23219 |
| lcbinint | 3317/3317 | 3317/3317 | 23219/23219 |

## lcbinint status coverage

Accepted here means public status OK, not independent scientific certification. `support_unproven` rows remain finite timing candidates and are included in the timing table.

| Case | Accepted value epochs | Accepted gradient-mode epochs | Gradient-valid components | Backends |
|---|---:|---:|---:|---|
| ordinary_point | 401/401 | 401/401 | 2807/2807 | point_source |
| wide_caustic | 358/401 | 358/401 | 2807/2807 | hexadecapole, point_source, seeded_radial_frontier_nested_fejer |
| resonant_uniform | 211/401 | 211/401 | 2807/2807 | hexadecapole, seeded_radial_frontier_nested_fejer |
| broad_source_uniform | 0/401 | 0/401 | 2807/2807 | seeded_radial_frontier_nested_fejer |
| large_source_uniform | 0/401 | 0/401 | 2807/2807 | seeded_radial_frontier_nested_fejer |
| large_source_ld09 | 0/401 | 0/401 | 2807/2807 | seeded_radial_frontier_nested_fejer |
| notebook_alpha180 | 356/401 | 356/401 | 2807/2807 | hexadecapole, seeded_radial_frontier_nested_fejer |
| large_source_ld05_user | 0/401 | 0/401 | 2807/2807 | seeded_radial_frontier_nested_fejer |
| near_limb_contact_117 | 0/27 | 0/27 | 189/189 | seeded_radial_frontier_nested_fejer |
| near_double_root | 0/30 | 0/30 | 210/210 | seeded_radial_frontier_nested_fejer |
| stratified_00 | 0/27 | 0/27 | 182/189 | seeded_radial_frontier_nested_fejer |
| stratified_02 | 25/25 | 25/25 | 175/175 | hexadecapole |

Three steady repetitions do not resolve very small timing differences. Finite outputs, successful measurement completion, public acceptance, and independent accuracy certification are separate claims.

Existing MicroLUX native artifacts were pinned by hash; source HEAD alone does not establish how those binaries were built. See external-provenance.json and validation.json for exact identities and per-case lcbinint acceptance/gradient-valid counts.

## 今回の読み取り

- 12ケースの定常中央値の合計では、値のみはlcbinintが最短（695.421 ms）。値＋全7パラメータ微分はautodiff-vbmが最短（1,221.100 ms）、lcbinintは2,679.492 msだった。これはケース構成を固定した計測時間の順位であり、同等精度を認証した順位ではない。
- case117ではlcbinintは値11.365 ms、値＋微分30.291 ms。全27点有限だが、supportは未証明のまま。
- lcbinintのstratified_00は値9.916 msに対し値＋微分1,247.031 msで、12ケースの微分付き総時間の約46.5%を占めた。次に追加費用の原因を調べるなら、この27点を区別する価値がある。今回は原因調査や追加の最適化は行っていない。
- lcbinintの値は3,317点すべて有限・数値収束。公開status OKは1,351点、support_unprovenは1,966点。勾配は23,219成分すべて有限だが、有効フラグは23,212成分で、stratified_00の1 epoch・7成分にfalseが残った。
- MicroJAXのstratified_00では値が27点中2点NaN（勾配モードの値も同じ）。他ライブラリの値と、4ライブラリの全勾配成分は有限だった。有限な勾配が返っても、対応する値がNaNの点を精度確認済みとは扱わない。

初回compile費用、容量警告、case117のライブラリ間の開きはraw/metadata/logに保存した。VBM family内の一致やライブラリ中央値を独立参照値とはみなさない。
