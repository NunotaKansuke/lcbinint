# 引き継ぎ資料：`multi_run_cartesian` テスト結果

作成日: 2026-09-16

これは、native Cartesian の deterministic multi-run fill について、結果だけを
次の作業者へ渡すための短い資料である。実装の詳細と元の benchmark protocol は
[詳細 handoff](HANDOFF_multi_run_cartesian_fill_algorithm_benchmark_20260909.md)
を参照する。

## 結論

- q--rho coverage extension を加えた最終 map は、protocol-clamped な 12 x 12
  bin（`q` 12、`rho` 12）で全 `144/144` cell が有効になった。
- VBM reference を `RelTol=1e-6` で全点再計算した。lcbinint の値、選択された
  `Nbin`、測定時間、速度比は変更していない。
- したがって、下表の error は `1e-6` reference に対する値で、speed comparison
  は元の同一 workload のままである。
- これは cache-warm pure finite-source kernel の比較であり、end-to-end
  LightCurve の速度則ではない。

## 結果の provenance

速度 benchmark の確定値は 2026-09-09 に次の checkout/build で取得した。

```text
branch:  multi-run-cartesian-fill
HEAD:    08c9e399ba026d4b8ffde0a9f706238612f6b3e6
extension: /rogue1_8/nunota/lcbinint/build/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so
extension SHA256: 3c5c3da4463801ca8bf1ef88b1c74f3240454bdaebf41a4db6837e038be8ee12
```

この branch/HEAD は結果の履歴を特定するための provenance であり、次の作業者が
ここへ checkout し直す指示ではない。新しい kernel を評価するときは、その実装が
入っている checkout の branch/HEAD/build hash を記録し、同じ corpus/protocol で
取り直すこと。

## 最終 summary

速度比は `R = t_VBM / t_lcbinint` とし、`R > 1` が lcbinint の勝ちである。
`p95 error` は VBM `RelTol=1e-6` reference との cross-code relative error。

| profile | target | measured epoch points | lcbinint win rate | median `R` | p95 error |
|---|---:|---:|---:|---:|---:|
| uniform | `1e-3` | 3608 | 22.118% | 0.566237 | `8.10e-4` |
| uniform | `1e-4` | 3607 | 0.610% | 0.149860 | `8.14e-5` |
| linear (`c=0.5`) | `1e-3` | 3608 | 67.960% | 2.23571 | `7.93e-4` |
| linear (`c=0.5`) | `1e-4` | 3608 | 60.033% | 1.60750 | `7.97e-5` |

`uniform, 1e-4` の 3607 は、元の lcbinint benchmark に残った 1 epoch の
`grid_unresolved` を速度比較の分母から除いたためである。VBM reference の再計算
失敗ではなく、恣意的な cell 除外でもない。

論文用の canonical base（160 configuration、coverage extension を含まない）の
headline は、linear source で `71.2%` (`1e-3`) / `63.5%` (`1e-4`)、uniform
source で `22.2%` / `0.7%`。coverage extension を含む上表は q--rho 図を埋める
ための diagnostic であり、160 configuration の iid speed law として置き換えない。

## 条件

- base 160 configuration + coverage extension 96 configuration（合計 256 configuration）。
- `s=[0.2,4]`, `q=[1e-4,1]`, `rho=[3e-5,1]` の log-uniform corpus。
- `d/rho` は `[0,0.4)`, `[0.4,0.8)`, `[0.8,1.2)`, `[1.2,1.6)`, `[1.6,2]`。
- `OMP_NUM_THREADS=1`、5 repeats、`max_source_bins=400`、point/search timeout 30 s。
- lcbinint は forced native Cartesian/Polar pure-kernel、VBM は direct
  `BinaryMag`/`BinaryMagDark`。dispatcher や Python overhead は含まない。
- coverage extension は q--rho の空 cell を埋めるための追加測定で、canonical
  base と分けて解釈する。

## 図と raw artifact

最終結果の root は次の通り。

```text
/tmp/lcbinint_pure_kernel_reference_all_1e-6_20260909
```

速度 scale を `1e-3`/`1e-4` 間で揃え、`R=1` を白にした比較用図:

```text
/tmp/lcbinint_pure_kernel_reference_all_1e-6_20260909/figures/q_rho_uniform_1e-3_vbm1e-6_all_matchedscale.png
/tmp/lcbinint_pure_kernel_reference_all_1e-6_20260909/figures/q_rho_uniform_1e-4_vbm1e-6_all_matchedscale.png
/tmp/lcbinint_pure_kernel_reference_all_1e-6_20260909/figures/q_rho_linear_1e-3_vbm1e-6_all_matchedscale.png
/tmp/lcbinint_pure_kernel_reference_all_1e-6_20260909/figures/q_rho_linear_1e-4_vbm1e-6_all_matchedscale.png
```

`1e-4` の error map を低誤差側まで見やすくした代替図:

```text
/tmp/lcbinint_pure_kernel_reference_all_1e-6_20260909/figures/q_rho_uniform_1e-4_vbm1e-6_all_lowerr.png
/tmp/lcbinint_pure_kernel_reference_all_1e-6_20260909/figures/q_rho_linear_1e-4_vbm1e-6_all_lowerr.png
```

再現用 manifest/script:

```text
/tmp/lcbinint_pure_kernel_confirm_full_20260909/merged_base/REPORT_controlled_pure_kernel.md
/tmp/lcbinint_pure_kernel_confirm_full_20260909/merged_final/REPORT_controlled_pure_kernel.md
/tmp/lcbinint_pure_kernel_confirm_full_20260909/merged_final/results.json
/tmp/lcbinint_pure_kernel_confirm_full_20260909/merged_final/summary.json
/tmp/lcbinint_pure_kernel_reference_all_1e-6_20260909/manifest.json
tests/diagnostics/recal2026/recheck_vbm_reference_all_pure_kernel.py
```

## 実装テストの確認

対象実装は `fill_all_cartesian_components_multirun()` から
`fill_cartesian_runs()` を呼ぶ native Cartesian 経路である。`LCBININT_CARTESIAN_FILL`
未設定または `run` が multi-run、`legacy` は比較用の旧 walker。

unit test では、複数 run、pinched/horseshoe、斜め接触、disconnected component、
duplicate/permuted seed、trace cap、boundary correction、coarse-to-fine split、
run budget fail-closed を確認している。

現行 checkout（`master` HEAD `3230411a2d24b80425ef5adf045695fd6c5e0715`）での
in-tree build 確認は次の通り。

```text
cmake --build build -j2                         : succeeded
ctest --test-dir build --output-on-failure      : 1/1 passed
focused Python regression                       : 122 passed
```

Python は editable install の古い extension を誤って読むことがあるため、確認時は
`PYTHONPATH=build` だけに依存せず、`build/lcbinint/_lcbinint*.so` を強制する。
今回の focused regression は `test_component_refinement.py`、
`test_binary_cusp_component.py`、`test_vbm_consistency.py`、
`test_point_source_safety.py` を対象にした。

## 次の作業者への注意

1. この資料の数値を新しい kernel の結果として再利用しない。新実装の checkout
   で同じ条件を走らせ、branch/HEAD、extension hash、input hash を新しく記録する。
2. canonical base と q--rho coverage extension の行を混ぜない。前者は論文用の
   speed headline、後者は図の coverage diagnostic。
3. native multi-run の結果と JAX FFI/microLUX の結果は別経路・別 benchmark である。
4. `R` の定義、thread 数、timeout、reference tolerance を変えた場合は、既存表の
   更新ではなく別 run として扱う。
