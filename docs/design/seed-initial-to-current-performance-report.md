# 作業開始時masterからの直接性能比較 — 2026-10-12

後続の原因調査・修正とfresh-process反復比較は [seed-runtime-cost-regression-report.md](seed-runtime-cost-regression-report.md) を参照。以下は修正前の履歴で、反復間のseed cache再利用を含む。

## 結果

開始時 `master@b51c00c566667fc2ed1fe640543219f480642002` をgit archiveから別sourceへ展開し、
現在と同じGCC/Release `-O3 -DNDEBUG`・Python・GSL・OpenMP設定でbuildした。
既存dirty checkoutやbuildは置換していない。
保存済み高解像度検証入力の48 source/lens組、nbin256、Cartesian/Polar、各3repeat。
各gridのrepeatごとのelapsed合計の中央値を比較。

| Grid | Initial master | Current development route | Time change |
|---|---:|---:|---:|
| Cartesian | 0.985257 s | 1.021726 s | 3.7%増 |
| Polar | 1.820072 s | 1.804779 s | 0.8%減 |
| 合計 | 2.805329 s | 2.826505 s | 0.8%増 |

**この配置変更・高解像度matrixでは、最初からの総時間改善は確認できない。**
nbin16/64・静的geometryで得た途中段階の短縮率や、critical曲線構築だけの短縮率を
加算して、masterからの改善率としてはいけない。
この結果を全workloadに対する速度率と一般化しない。source/fill費用の分布で比率は変わる。

## 比較条件と値の差

同じ保存済み実入力、limb darkening c=.5、point/hex shortcut無効、nbin/max_source_bins=256。
各repeatのcurveはfresh。大半のepochでs/qが変わる。初期側のsourceで新たな入力を生成していない。
Mandatory centre rootsと通常caustic構築もelapsedに含む。Python呼び出し費用も含む。
実際のorbital-motionモデル全体の光度曲線benchmarkではない。
OpenMP/BLAS各1 thread、初期→現行のserial別プロセス。build時間は含まない。

現行は `critical-seeds`、caustic factor、geometry polar grid、Cartesian geometry outer guard、
critical continuationを有効化。full critical-support/lattice certificateは無効。
開始時masterは追加実験flagなしの元の経路。

Cartesian最大相対差 1.67e-16、受理状態差0。
Polar最大相対差 6.95e-05、受理状態差0。
Polarは初期のseed由来角度格子と現行のgeometry由来角度格子が異なるため、
この比較で丸め誤差内の値一致は主張しない。
格子/frontierをそろえたseed置換単体の精度検証は別レポートで192件一致を確認済み。
この測定は元master対現行の費用比較で、両版の絶対flux精度保証ではない。

## 保存

Script: `tests/diagnostics/recal2026/seed_initial_to_current_benchmark.py`。
Artifact: `tests/diagnostics/results/recal2026/seed-initial-to-current-20261012-v1`。
Source archive/build: `build-seed-initial-comparison-20261012`。
Initial native SHA: `9afde6c8ac43bcfec6f291d6a8d87943e6869f21ca02c0d3f652ebd31a2609af`。
Current native SHA: `e8bfa306fea313193c8880fc9eebbd2553ae9a978c6c49f4876de067484a88fb`。

現行に残る追加処理の費用配分はこの比較だけでは未特定。
root要求削減と総時間改善を分けて扱う。総速度の改善を達成したとして標準昇格しない。
