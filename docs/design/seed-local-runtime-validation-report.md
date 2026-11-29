# Seed削減版の追加検証 — 2026-10-12

## 結果と受理範囲

十分な解像度で従来の密なprobe/root版と削減版を比較する、というユーザーの指定範囲で検証した。
`nbin=256/512`、48 source/lens入力 × 2 grids × 2 resolutions = **192比較**。
**最大相対差 1.67e-16、受理状態の不一致0**。
`nbin=256`だけの同じ96比較を別プロセスで3回再測定しても全件一致した。
これはseed置換の一致検証であり、絶対増光率精度や任意の入力に対する数学的保証ではない。
粗い格子の分断・nbin設計・誤差推定は今回の受理範囲外。

## 入力と実行経路

9 lens configurations: close/intermediate/wide、resonant、equal-mass topology境界近傍、
q約1e-5–1。各geometryのfold/cusp付近と、q>=.01の小枝、既知のPolar斜め接続ケースを含む。
小さいqの極小central causticの高解像度全域探索はこの限定matrixに含めない。
保存された実入力でsとqを微小にずらし、同一geometryのwarmupで費用を隠さない。
既知の斜め接続2ケースのみ同一geometryの反転対を保持した。
実際のorbital-motion light-curve model全体を測ったものではない。

baselineとruntimeは同じビルドの別プロセス、同じsource・s・q・rho・nbin・limb darkening c=.5。
点光源・hexadecapole shortcutを無効化、component refinementは通常通り有効。
Polarは両版を同じgeometry由来の角度格子と8近傍frontierにそろえた。
Cartesianは両版に同じgeometry outer guardを適用した。
従来4近傍版との比較によって探索法の変更をroot代替の差と混同しない。

削減版には全体coverage・中心Krawczyk・全格子証明のflagを設定しない。
**runtimeの全体証明呼び出し0**。未確定count/局所seed未カバー時のincremental fallbackは有効。
nbin=256/512全体の追加support quintic要求は各grid **4416 → 626 (14.2%残存)**。
必須の中心像求解とcaustic構築のquartic求解はこのcounterに含まれない。

## 速度（nbin=256、3回、serial fresh processes）

OpenMP/BLAS各1 thread。1 repeatは48入力/grid。同一入力、同一ビルド。
median of per-repeat grid elapsed-time sums:

| Grid | Dense probes | Reduced runtime |
|---|---:|---:|
| Cartesian | 1.048941 s | 1.040547 s |
| Polar | 1.839202 s | 1.823909 s |

このmatrixでは大きな速度低下はなく、ほぼ同程度。約1%の差を一般的な高速化率とは扱わない。
時間にはgeometry変更ごとの通常caustic構築も含む。全体証明の2.3倍費用はこの経路にない。

## その他の実行済みテスト

- 現在のRelease sourceから `test_core` と `test_boundary_support` をbuildし、
  `ctest -R '^unit_(core|boundary_support)$'`：**2/2 pass**。
  後者には区間演算のquad比較、discriminantの既知3/5像、2000ランダム点でのroot比較、
  対称性・未対応丸めmode等のチェックがある。
- 元/反転Polarケース、nbin16/64：8件すべて増光率・格子fingerprint一致。
- nbin128/256予備比較：128で2件の微小差、256では96件全一致。
  予備失敗は削除せず `seed-local-runtime-validation-high-20261012-v1` に保存。

## スコープ修正前の探索履歴

nbin8/16の620件比較と全格子診断も実行した。粗い格子では差・未解決例を記録した。
従来版自身にも格子到達漏れがあり、両版の全格子補完が完了した540件では丸め誤差内で一致。
この問題をseed redesignの未達条件にする判断は、ユーザーの追加指示で取り消した。
nbin64の小central-caustic入力で長時間掛かった探索は中断・入力/checkpoint保存。
その例を合格と数えていない。これらの格子補修やnbin改善は実装していない。

## 再現と保存

Script: `tests/diagnostics/recal2026/seed_local_runtime_validation.py`。
本比較 command:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
LCBININT_PROBE_BUILD=/rogue1_8/nunota/lcbinint/build-boundary-support \
/home/nunota/.miniconda3/envs/myenv/bin/python -m tests.diagnostics.recal2026.seed_local_runtime_validation \
 --high-resolution --matched-frontier --bins 256 512 --output NEW_PROJECT_OUTPUT
```

Results: `seed-local-runtime-validation-high-20261012-v2`、
`seed-local-runtime-validation-timing-20261012-r1`～`r3`、
`seed-local-runtime-polar-20261012-v2`。
Unit logは初期 `seed-local-runtime-validation-20261012-v1/unit-tests.log` に保持。
Native SHA256: `e8bfa306fea313193c8880fc9eebbd2553ae9a978c6c49f4876de067484a88fb`。
Current baseline HEAD: `b51c00c566667fc2ed1fe640543219f480642002`。
Source/native/input hashes: `seed-local-runtime-validation-final-20261012/manifest.json`。
標準経路の昇格・nbin則・Bennett係数の変更はしていない。
