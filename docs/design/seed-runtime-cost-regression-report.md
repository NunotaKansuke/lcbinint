# Seed最適化の費用逆転：診断処理の漏れと修正

2026-10-12。ユーザーの速度悪化原因調査に対する限定実測。

## 原因

1. Cartesian run scanに、境界モデル診断用の内側2点を保持する7引数callbackを常に渡していた。
   templateが毎inside cellでoptional neighbour statesを更新しており、診断flagがoffでも費用が発生。
   今回の48入力ではinside cellsは121,392,195。root要求は数千で、回数の桁が違う。
2. `representative_probes_enabled()`を`probe_stats_enabled()`の条件にしていたため、
   seed削減を選ぶだけで統計・時計の記録が有効になっていた。この連動も削除。
   統計だけを外したablationではCartesianの悪化率は3.7%→3.6%程度で、主因ではなかった。
3. 高解像度matrixでは元々support rootの時間割合が小さい。
   初回（source seed cache未再利用）の48入力で、masterの2208追加root要求は約3.35ms、
   現行313要求は約0.51ms。節約は約2.84msにとどまる。
   診断用neighbour保持の追加費用約30msが、それを上回っていた。

## 修正と切り分け

正常経路は5引数callback、境界診断を明示した場合だけ7引数callbackへdispatchする。
判定はscan外で行う。通常scanは追加の2点を保持しない。
物理境界のBennett重み・root refinement・inside predicate・nbin・面積受理条件は変更していない。
全体coverage/Krawczyk/lattice証明も実行していない。

stats-only版とcallback分離後版の同一入力・初回stage profile：

| | 変更前 | 変更後 |
|---|---:|---:|
| Cartesian fill | 0.969767 s | 0.940413 s |
| map queries | 123,676,025 | 123,676,025 |
| inside cells | 121,392,195 | 121,392,195 |
| additional root requests | 313 | 313 |

増光率は全件完全一致。stage differenceは約29.4ms。
別の3-repeat total-time comparisonも約3%の短縮を示した。
モデル診断on/offの48入力でも値は完全一致し、診断onでは872850 model edges/再利用nodesを記録。

## 反復計測のキャッシュ修正

旧benchmarkは同一プロセスで同一入力を3反復し、2/3回目のsupport root要求が0になっていた。
curveを作り直すだけではこのseed cacheを無効化できなかった。
3反復のmedianを、毎geometry変更でrootを削る効果の測定として扱うのは不適切だった。
旧出力は削除せず保持。更新scriptは**版・grid・repeatごとに別fresh process**を起動する。
各grid/反復の48入力は保存済みの実数値を両版に渡す。
静的geometry warmupはなく、ケース間のs/qは変わる（既知の斜め接続反転対を除く）。

## 最終：masterとのfresh-process比較

nbin256、48 inputs/grid、3 repeats、OpenMP/BLAS各1 thread、Release同条件。
中央値は各反復の48 elapsed timesの合計から求めた。

| | master | 修正後 | 時間変化 |
|---|---:|---:|---:|
| Cartesian | 0.992808 s | 0.999661 s | 約0.7%増 |
| Polar | 1.832355 s | 1.813608 s | 約1.0%減 |
| 合計 | 2.825164 s | 2.813269 s | 約0.4%減 |

したがって**大きなCartesian悪化は取り除けたが、全体の大幅な速度改善は未達**。
小さい差を一般的な速度率と扱わない。
masterとのCartesian値差は丸め誤差内。Polarはmasterのseed由来角度格子と現行のgeometry格子が
異なり、最大相対差6.95e-5（受理状態差0）。格子/frontierをそろえたseed置換の一致は下記で別検証。

## 修正後の検証

- nbin256/512、192 paired seed comparisons：最大相対差1.67e-16、受理状態不一致0。
- `unit_core`, `unit_boundary_support`: 2/2 pass（今回のsourceで再build）。
- 診断callbackのon/offで48値完全一致、on時の診断生成も確認。
- `git diff --check`。

粗い格子の分断、nbin則やflux誤差推定はユーザー指定通り対象外。
この高解像度matrixでrootだけをさらに削っても総時間短縮の上限は小さい。

## 保存

`seed-cost-stats-fix-20261012-v1`: 統計自動有効化の除去のみ。
`seed-cost-neighbour-dispatch-20261012-v1`: callback分離ablation（旧反復法）。
`seed-cost-stages-before-20261012-v1`: 分離前のstage counters（初回の値を使用）。
`seed-cost-fresh-repeats-final-20261012-v1`: 最終timing、診断callback照合、unit log、source/native manifest。
`seed-cost-fix-validation-high-20261012-v1`: 修正後192 paired comparisons。
更新script: `tests/diagnostics/recal2026/seed_initial_to_current_benchmark.py`。
Initial native `9afde6c8ac43bcfec6f291d6a8d87943e6869f21ca02c0d3f652ebd31a2609af`、final native `204aedd9cec21afee168e800e126ebd7caa6d4c492d28c08eaae36a35ce9c54d`。
