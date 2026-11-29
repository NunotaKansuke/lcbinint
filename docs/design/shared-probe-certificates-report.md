# 改造済みfillを前提にした共有probe証明の測定

## 前提の訂正

Cartesianの標準経路は既にdeterministic multi-run fillである。`cartesian_run_fill.hpp`は各runの隣接行を走査し、分岐したrunもfrontierに登録する。parity制限はlegacy経路に限られる。今後はfillの再改築ではなく、古いprobe ladderから代表seedを選ぶ。

連続した像と格子連結成分は区別する。caustic-freeなsource領域に属するprobeの連続像は接続するが、細い像が離散化で切れる場合の到達性までこの証明だけで保証しない。

## 実装

- `monotone-rays`: 細かいoffset群のK勾配を一度だけ囲み、代表点とprobeの符号一致と区間内の単調性で接続を確認。成功時は像数だけ返し、新seedとroot求解を省く。
- `fine-boxes`: 同じ細かい群のrectangle全体を一度だけ評価。Kの符号が確定すれば、その箱内の代表求解だけで以後のprobeに像数を返す。箱外の代表は流用しない。
- 確定できなければ既存の完全root求解。どちらも実験用環境変数で選択し、標準経路は維持。

## 測定

master派生 `b51c00c566667fc2ed1fe640543219f480642002` のdirty source。Release/GCC 11.5、Python 3.10、OMP/BLAS 1 thread。5配置×Cartesian/polar×nbin 16/64×3 repeats×64 epochs。両側でseed非依存polar geometry gridを使用。caustic cacheをwarmupした静的配置の総kernel時間。各directoryのsource snapshot、extension hash、command、値、counter、時間を保存。

| 候補 | support root要求の残存率* | 総時間比の範囲 (候補/標準) | 増光率の最大相対差 |
|---|---:|---:|---:|
| monotone | 87.90% | 0.9976–1.0393 | 1.71e-16 |
| fine | 99.91% | 0.9987–1.0252 | 0 |

*各workloadのmedian時間に対応するcounterを集計。全rootの内部retryやcentre求解を数えた率ではない。warmup後の履歴により要求数が僅かに変わる配置もあるため、試行ごとのraw counterを保持する。

## 結論と残作業

単調性の共有で一部の配置は約17% rootを削減できるが、総時間の有意な改善はまだ示せない。細かい箱の一括符号評価もほぼ確定できず、速度改善に採用しない。root残存20%以下の目標には届いていない。

今回の不利な結果は改造済みfillの制約ではなく、source-planeのK enclosureの過大評価と証明費用に起因する。次は広いrectangleを繰り返し囲む方式から、probe方向に制限した一変数多項式の係数を群単位で準備する方式を検討する。区間全体で符号を確定できる群だけ代表求解し、判別式の点評価・各像Krawczykを毎probeに重ねない。

今回の標準一致は独立精度の証明ではない。cusp/grazingの独立holdout、格子の到達性、orbital motionの総時間、面積誤差保証は未完了。

成果物:

- `tests/diagnostics/results/recal2026/monotone-probe-rays-20261012-v2/`
- `tests/diagnostics/results/recal2026/fine-probe-boxes-20261012-v1/`

## 後続の実装と測定

上記は共有enclosure方式の当時の結果。後続ではcached critical curve上の代表seedを
利用し、必要なprobeだけ追加求解する方式へ進めた。root要求と総時間の改善、
seedに依存していたBennett guardの修正、残る連続coverage保証は
[critical-seed-and-incremental-fallback-report.md](critical-seed-and-incremental-fallback-report.md)
に記録する。
