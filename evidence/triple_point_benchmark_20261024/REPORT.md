# Triple direct-point integration comparison

光度曲線 API は使用していない。9 個の一点設定について、一様光源と線形周辺減光 u=0.5 を試した。どの実装も正解とは仮定しない。差は実装間の差であり、真の誤差ではない。

## 測定条件

- Intel Xeon Gold 6530 の CPU 0 に固定、同時に 1 プロセス。OMP/BLAS/MKL は 1 thread。VBMicrolensing 5.5、Singlepoly。
- 原点・軸の規約の差を避け、同一の実レンズ位置 3 個、総和 1 の質量、source x/y/rho を渡す。角度と距離は全て総質量 Einstein radius 単位。入力とハッシュは各 phase の manifest.json、対応する s,q,q2 等は canonical-inputs.json。
- algebraic は `triple::integrate<false>` を直接呼ぶ。通常欄は毎回の支持境界探索を含む。prepared 欄は同じ x,y,rho,レンズ配置に対する検証済み支持計画を再利用し、その作成時間を別保存する。別の光源位置にこの再利用時間を適用できない。
- floodfill は `FiniteSourceMagnifier::triple_mag` に Cartesian finite_mode=1、point/hex 無効、automatic_source_bins=false を指定。point-source seed 用評価は時間に含む。全 flood 行で実際の method=2 を確認した。粗い格子との誤差比較と、当該 API 内部の支持・種探索も含む。source_bins は格子解像度パラメータで、全平面の単純な N×N pixel 数ではない。
- VBM は点光源/hex router の MultiMag2 を使わず、一様光源は MultiMag、周辺減光は MultiMagDark。Tol と引数 tolerance を一致させ、RelTol=0。VBM は返り値に収束フラグや誤差推定を公開しないため、有限値を収束証明とは扱わない。
- geometry オブジェクト生成・Python import・プロセス起動・I/O は計時外。初回は cold として別保存。下表は同一プロセス 3 回のうち初回を除いた 2 回の中央値。floodfill は初回の caustic cache、VBM は初回の内部準備を経た時間。algebraic の通常欄は支持計画を毎回作り直す。prepared の準備時間は CSV/JSON を参照。
- main 比較は全実装 absolute tolerance=1e-7, relative tolerance=0。floodfill は解像度上限を固定しているため、この要求を満たせない結果もそのまま残す。速度だけで同精度と解釈しない。
- pilot では一様光源 tol=1e-5 / flood32、sweep では tol=1e-7 / flood64,128 (flood のみ tol=1e-5)、refinement では algebraic1e-9・VBM1e-6/1e-8・flood256/512/1024(tol1e-5)、matched では flood1024/2048(tol1e-7)。1 job 45 秒・仮想メモリ 4 GiB 上限。全 run は完了、timeout child は終了させた。

## 一様光源の実測時間

単位 ms。各行の algebraic と VBM の設定は同じ absolute tolerance=1e-7。

| case | algebraic total | algebraic prepared | VBM | flood2048 | flood reported converged |
|---|---|---|---|---|---|
| regular | 67.67 | 43.01 | 1.406 | 160.6 | no |
| contact | 200.2 | 134.4 | 12.46 | 804.6 | no |
| large | 436.5 | 369 | 12.18 | 520.7 | no |
| asymmetric | 144.7 | 104.9 | 3.998 | 270.9 | yes |
| planet | 1631 | 28.11 | 4.656 | 804.9 | no |
| far | 58.11 | 36.22 | 1.005 | 92.95 | no |

通常の algebraic は、この 6 点では VBM より約 16–350 倍遅い。支持探索を再利用した prepared でも約 6–36 倍遅い。惑星質量比の点では総時間約 1.6 s に対して積分自体約 28 ms で、支持探索が支配する。これは同一 epoch の再利用効果であり、異なる位置の列への普遍的な速度向上ではない。

## 周辺減光 u=0.5 の実測時間

| case | algebraic total | algebraic prepared | VBM | flood2048 | flood reported converged |
|---|---|---|---|---|---|
| regular | 65.47 | 45 | 54.59 | 225.1 | no |
| contact | 219.3 | 155.6 | 1277 | 1072 | no |
| large | 434.3 | 364.2 | 1263 | 726.5 | no |
| asymmetric | 154.1 | 112.9 | 365.9 | 375 | yes |
| planet | 1645 | 39 | 276.6 | 1130 | yes |
| far | 57.45 | 35.77 | 3.17 | 129 | no |

接触付近・大きな光源・非対称配置では algebraic が VBM より速い。ただし、この領域で値の差も残るため、同じ真の誤差を達成した速度比較とは確定できない。

## 値の一致と設定依存性

| case | algebraic uniform mu | abs(A−VBM) uniform | abs(A−flood2048) uniform | abs(A−VBM) u=0.5 |
|---|---|---|---|---|
| regular | 1.788003930681 | 5.8e-10 | 1.41e-06 | 6.08e-08 |
| contact | 8.398377196409 | 1.65e-09 | 2.08e-06 | 6.79e-06 |
| large | 5.742464202408 | 2.01e-09 | 3.81e-06 | 2.99e-05 |
| asymmetric | 2.944315377681 | 5.11e-11 | 3.58e-07 | 6.57e-06 |
| planet | 8.891362053608 | 3.21e-11 | 3.87e-07 | 1.46e-07 |
| far | 1.031108411633 | 1.5e-09 | 2.05e-07 | 2.79e-08 |

一様光源での A−VBM の絶対差は最大 2.01e-09。algebraic の atol1e-7→1e-9 の変化は、一様/周辺減光を含む 12 問題で最大 4.52e-11。これらは設定依存性の確認であり、真値に対する証明ではない。

VBM の u=0.5, tol1e-8 は contact と large で 45 秒 timeout、返り値なし。他の 1e-8 計測・全 timeout は raw に残した。tol を小さくした差分だけを誤差保証とは扱わない。

floodfill は 32→64→128→256→512→1024→2048 を比較。値・誤差推定・収束判定は単調でない。例：

| bins | regular uniform mu | estimated error | reported converged | requested atol |
|---|---|---|---|---|
| 32 | 1.7882734211507 | 0.000226 | False | 1e-05 |
| 64 | 1.7884224179494 | 5.63e-05 | False | 1e-05 |
| 128 | 1.7879167824593 | 1.4e-05 | False | 1e-05 |
| 256 | 1.7880138226454 | 9.7e-05 | False | 1e-05 |
| 512 | 1.788015651084 | 1.83e-06 | True | 1e-05 |
| 1024 | 1.7880003969411 | 2.81e-05 | False | 1e-05 |
| 2048 | 1.7880053375544 | 1.41e-05 | False | 1e-07 |

matched の floodfill は 3/24 設定で収束判定。収束判定のある行でも、双方の誤差推定区間が重ならない例がある：

| case | u | abs(A−flood) | A estimated error | flood estimated error |
|---|---|---|---|---|
| asymmetric | 0.0 | 3.58e-07 | 8.46e-08 | 9.12e-08 |
| planet | 0.5 | 1.55e-07 | 5.83e-08 | 2.66e-08 |

少なくとも推定値同士は整合しない。誤差推定は厳密な区間保証ではなく、この観測だけからどちらの値が誤りかは決めない。

## 対称性と失敗例

| case | u | algebraic mu | algebraic stop | VBM mu | flood1024 mu |
|---|---|---|---|---|---|
| contact_rotated | 0.0 | 8.398377196409 | converged | 8.398377194551 | 8.398376467431 |
| contact_rotated | 0.5 | 8.630749933898 | converged | 8.630755188541 | 8.6307491155 |
| collinear | 0.0 | 6.810138403908 | converged | 6.810138403867 | 6.810135350931 |
| collinear | 0.5 | 6.958131956097 | converged | 6.958142105321 | 6.95812977987 |
| symmetric | 0.0 | — | lens_radius_event | 1.335045925156 | 1.335040945075 |
| symmetric | 0.5 | — | lens_radius_event | 1.33303010716 | 1.333026643679 |

contact_rotated は contact を角度0.7 rad 回転し、0.3−0.2i 平行移動した同じ物理配置。対応する値の絶対変化：

| u | algebraic | VBM | flood1024 |
|---|---|---|---|
| 0.0 | 0 | 2.09e-10 | 1.34e-05 |
| 0.5 | 1.78e-15 | 1.53e-06 | 8.27e-06 |

symmetric は等質量の正三角形・中心光源 rho=0.1。algebraic は一様/周辺減光とも `lens_radius_event` で有限値を返せなかった。イベント探索は完了しているが、正準座標系で 2 レンズの半径が 1 ULP 異なり、その間の極薄パネルの代表半径がレンズ半径ガードに当たる。`diagnose.cpp` / `symmetric-diagnosis.json` に同じ入力での再現を保存。今回の比較中にアルゴリズムは変更していない。これは今の支持/パネル境界処理の具体的な未対応例であり、NaN を隠して成功扱いしていない。

## 補助的な独立求積

前段で保存済みの原写像の GK61 求積（contact/regular/large/asymmetric）も確認した。対象 source の全ハッシュが当時と一致し、ログ自身の SHA256 も当時の manifest と一致する。今回の速度表には混ぜていない。GK と algebraic の周辺減光値は約 2e-11 以下で一致する。ただし GK は角方向 topology と支持イベント計画を共有するため、支持取りこぼしに対する独立検証ではない。元ログと manifest の provenance は `prior-reference-check.json` に保存。

## 保存物と再現

- 192 jobs、465 回の完了した timed call。timeout は 2 jobs。全 finite-source 未収束・未対応・timeout を含む。
- 各 phase/*.json: commands、要求設定、全反復、誤差推定、status、診断、時間。*.stdout は未加工の子プロセス出力。
- summary.csv / summary.json: 集計。canonical-inputs.json: raw geometry と primary-axis の x,y,rho,s,q,q2,sep2,ang。
- point.cpp / build.sh: 直接 C++ API の比較 harness。run.py: 逐次実行・時間上限・VBM 呼び出し。phase/run-source.py は実行時 script の保存版。
- source-state.patch / source-snapshot.tar.gz / provenance.json: 作業中ソース、build flags、バイナリ・入力・結果のハッシュ。既存の未コミット変更を含む状態を記録し、変更・削除していない。
- 再現: checkout root で `bash evidence/triple_point_benchmark_20261024/build.sh`。保存版 runner を使う場合は当該 run-source.py を benchmark ディレクトリへコピーして実行する（__file__ に基づき出力先が決まる）。現在の `run.py matched` / `run.py stress` は保存済み行を再利用する。独立に再実行するには別の出力先へ runner と harness を用意する。

次に改善するなら、惑星質量比での支持探索コスト、等半径レンズのパネル境界処理、floodfill の推定誤差と格子位相依存性が具体的な対象になる。周辺減光の VBM 差は、annuli/contour の双方を分離した追加診断が必要。
