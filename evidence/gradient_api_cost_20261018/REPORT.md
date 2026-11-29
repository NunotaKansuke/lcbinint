# 微分付き LightCurve の追加費用 — 2026-10-18

対象は `experiment/algebraic_boundary` の `e740210b`。
通常版のソース・native binary は変更していない。計測用コピーと standalone executable
だけを本 evidence directory に作成した。

## 結論

追加費用の主因は C++ 積分内部の微分専用 close-pair 探索、探索後の再積分、
Gauss 節点による tangent replay、接触時の regular-chart 再評価である。
公開 Python API から値と微分が二重に呼ばれることが原因ではない。
hexadecapole にも、値計算後の像の根の再計算が残っている。

「積分器は常に1.2倍で、APIが2倍に膨らませる」という説明は、この条件には当てはまらない。
以前の小さい比率は別の幾何・要求精度・タイミング条件の結果であり、全条件の上限ではない。

## 同じノートブック条件での公開API計測

401点、s=1.5、q=.01、rho=.001、tE=10、u0=-.01、alpha=180（既存APIにそのまま渡す値）、
t=-.8…+.8、linear LD=.5、atol=rtol=1e-4。float64、CPU affinity 1 core、
OMP/OpenBLAS 1 thread。別のlensでコード経路を一度呼び、各対象callはepoch cachesをclearする。
値・微分の順番を交互に7回計測。以下は中央値。

| 範囲 | 値 | 値＋微分 |
| --- | ---: | ---: |
| 公開 LightCurve 全体 | 18.55 ms | 62.97 ms |
| 積分47点の C++ epoch | 10.95 ms | 51.08 ms |
| hexadecapole354点の C++ epoch | 7.40 ms | 11.62 ms |
| epoch外の準備・変換・Python等 | 0.20 ms | 0.28 ms |

中央値を個別に計算しているため、列の各行の和には小差がある。
積分ノード数は4876 → 13637。経路選択は両方とも47 integral / 354 hex。
ノートブックに保存された38.29 / 73.72 msは初回利用を含む1回計測で、上記の反復中央値とは
計測条件が異なる。同じbinary hashで、初回と反復の差も `breakdown.json` に記録した。
今回の約3.4倍を「直前のコミットで遅くなった」と解釈してはいけない。

## C++内部の分解

通常版と同じO3/gnu++17で計測用コピーをcompileし、同じ401点を3回評価。
初回を除いた2回の中央値。通常版と候補値・ノード数が両モードで完全一致することを確認。
追加timerの侵入による小さい差があり、公開API時間とは別計測。

| 処理 | 時間 | 回数 |
| --- | ---: | ---: |
| 微分用 close-pair 形状探索 | 11.64 ms | 47 |
| 形状探索後の追加積分 | 10.01 ms | 10 |
| regular-chart での接触再評価 | 9.55 ms | 1 |
| source-disk の判定・修復 | 1.43 ms | 48（初期47＋修復1） |
| hexadecapole の追加解析微分 | 4.27 ms | 354 |

上の行は別々の範囲。Gauss tangent replayの8.10 ms / 11呼出しは、
「追加積分」およびその前の積分に含まれるので、上の表へさらに足してはいけない。
source-disk 内の細密caustic cover構築は1.09 msで、source-diskの1.43 msに含む。

fused frontier全体は36.84 msで、うち形状探索11.64 ms、追加積分10.01 ms。
これらを除いた初期積分・探索などは約15.19 ms。値のみのfrontierは7.88 ms。
通常の初期tangent計算も、この条件では1.2倍に収まっていない。

特に index219、t=.076 は、値の約.3–.4 msに対し微分付き約12.4 ms。
内訳は fused 約10.95 ms、そのうちregular-chart約9.32 ms、
続いてsource-disk修復約1.35 ms。最終的な診断は `tangent_chart=smooth_source_disk`。
つまりregular-chartで大きな計算をした後、最終結果は別座標の計算結果へ置き換わる。
seed再生成の差は全47点の合計で約.02 msで、今回の膨張を説明しない。

## コード上の対応

- `python/lcbinint/__init__.py:1401` 以降は、nativeが返した7列のgradientをそのまま返す。
  この条件では別のJacobian計算・有限差分は呼ばない。
- `.../algebraic_boundary/tangent/seeded_radial_frontier.hpp:579` の `geometry_experiment::detect`
  が初期積分後に形状を調べ、同ファイル616行付近で追加積分する。
- `.../tangent/adaptive_epoch.hpp:2399` が Gaussian tangent replay を実行する。
- `.../algebraic_boundary/fused_gradient.cpp:60` 以降の接触処理が
  `fold_maps=false`、`initial_level=8` でregular-chartを再評価する。
- `finite_source_magnifier.cpp:7548` 付近で、その結果に応じてsource-disk修復を再試行する。
- `algebraic_boundary_autodiff.cpp:111` 付近で、hex微分専用の新しいPointSourceMagnifierを作り、
  stencilの各位置で `binary_images` を再度解く。値側の13点の像は引き継がない。

## 次に詰める順番

1. 最終的にsource-diskを採用する幾何を早い段階で判定し、使われないregular-chart再評価を
   避ける。現在のcase081/117等の安定化条件は保つ必要がある。
2. close-pair探索の結果を最初の積分計画へ共有し、積分後の発見による再積分と
   Gaussian replayの重複を減らす。形状確認そのものを省略する提案ではない。
3. hexの値と微分で同じ13点の像・根を共有する。

これは原因調査と改善方針であり、上記の高速化はまだ実装・検証していない。

## 再現

既存の `build-route-unified` を使用する。

```sh
python evidence/gradient_api_cost_20261018/profile.py
python evidence/gradient_api_cost_20261018/matrix.py
python evidence/gradient_api_cost_20261018/export_geometry.py
python evidence/gradient_api_cost_20261018/instrument.py
python evidence/gradient_api_cost_20261018/instrument_geometry.py
bash evidence/gradient_api_cost_20261018/build.sh
# native_profileは同じ1 coreへ固定して実行する。引数はgeometry.txt。
# 出力をnative_geometry_stages.txtへ保存後:
python evidence/gradient_api_cost_20261018/analyze.py
```

ここでのpythonは `/home/nunota/.miniconda3/envs/myenv/bin/python`。
通常版のnative hashと全samplesは `breakdown.json`、条件変更の比較は `matrix.json`、
C++各段階は `native_geometry_stages.json/.txt`。
