# 代表probeとsource領域の判別式

2026-10-12、`feature/boundary-error-and-discriminant-support`。
baseline `b51c00c566667fc2ed1fe640543219f480642002`、未コミット。

後続の原因切り分け: [polar-seed-grid-report.md](polar-seed-grid-report.md)。今回のpolarの差はseed集合に依存する角度格子変更で説明され、同一格子では全768 target epochの値が一致した。以下の差を成分欠落・fillのseed順序依存の証拠として使わない。

## 実装

`LCBININT_REPRESENTATIVE_PROBES=1` のみで有効な実験経路を追加した。
既存のextremumごとのnormal/tangent各方向について、全offset probeを囲むsource rectangleを作る。
rectangle全体の判別式と座標退化因子を外向き丸め区間で評価し、符号が確定した群だけ、最初の消費probeで全像位置を求める。その群の以後のprobeは同じ像数を返し、root solveとseed追加を省く。
区間が符号を決められない群・軸を含む群は全probeの完全root solveへ戻す。
代表probeのroot数とrectangle判定が不一致なら、その群の省略を無効化する。

既存certificate traversalをcandidate情報を受け取れる内部関数に分離した。positionだけを受け取る従来のinterfaceをwrapperとして保持し、既定経路とJet経路の停止条件は同じ。

判別式の点評価では係数正規化をpower-of-twoの乗算に変更した。区間・誤差filterの演算で丸めを包み、極端な指数でscaleが使えなければ従来の除算へ戻す。
source rectangle評価の符号保証と単なる端点の像数一致を混同しない。

## 作用域

rectangle内で実五次多項式の判別式、縮約因子、sourceのy座標が0から離れていれば、群のprobe間にcausticが隠れることを除外できる。各probeはdisk内部にあり、diskは凸なので、probe間の線分に沿う像の連続性を利用できる。

ただし連続imageの連結性から離散fillの到達性は自動的には従わない。
訂正（2026-10-12）: fold近傍seedのparity pinningとclaimed-cell登録の順序による
制約は旧walkerについての記述である。現在のCartesian標準経路はparity-freeの
deterministic multi-run fillで、到達した格子成分を走査する。代表seed削減は
この改造済み経路を前提に進める。
既存のsupport proven flagもこの問題を含むflux誤差の保証ではない。実験switchを用いた値を、そのまま受理保証やdefault昇格の根拠にしない。

## 測定

前段階と同じ2 trajectory、Cartesian/polar、nbin=16/64、linear LD、64 epoch、3反復、OMP/BLAS各1 thread。
baseline、点判別式のshadow、代表probe実験をfresh processで比較する。結果cacheを温める同一入力のwarmupは使わない。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tests.diagnostics.recal2026.boundary_support_pilot \
  --build /tmp/lcbinint-boundary-support-build \
  --reference-build /rogue1_8/nunota/lcbinint/build \
  --representative --count-ablation --output /tmp/representative-probes-reproduction
```

最終結果は `tests/diagnostics/results/recal2026/representative-probes-20261012-v2/`。v1はrectangle経路のみの初回測定として保持する。
point判別式のroot照合、baselineの既存buildとの一致、source snapshot・hash、代表実験の値の変化・root回数・box判定時間を保存する。
baselineからの値の変化は独立参照に対する誤差ではない。実験の受理状態は `UNASSESSED` として記録する。
software test suiteの追加・実行はしていない。独立buildと既存数値pilotの結果を扱う。

## 同じ像数によるseed省略の診断

`LCBININT_REPRESENTATIVE_PROBES=count-ablation` は別の、意図的に未保証な診断経路である。
各方向の最初のprobeを完全に解き、以後は判別式の像数がその代表と一致したときだけrootとseed追加を省く。像数の変化・未確定なら完全に解く。
rectangle判定の代用にはしない。同じ像数の間に短いcaustic crossingがないことや、同じimage成分に属することは保証しない。

この経路は現在のfillに対するseed依存性を検出し、保証された代表化を進める前に必要な修正を特定するために設けた。
既存certificateのcount traversalは維持するが、そのsupport flagを新しいseed網羅性の証明と扱わない。root回数が減ったことと科学的受理を分離して記録する。

## 結果

### 領域を保証する経路

全workloadでrectangleの符号は不確定。median反復の試行群数はs=1.3で1,780、s=1.1で876、確定群0、root省略0だった。
baselineからの値の変化0、追加時間はbox counterで約0.5–0.8 ms/light curve。
これは「群に必ずcausticがある」という結果ではない。広いsource区間で係数・行列式の依存性を失う評価が、符号を決められなかった結果である。
この粗いrectangle評価を無条件に細分化する開発には、今回の時点で進まない。

### count-only ablation

| s, q | grid | nbin | baseline root数 | ablation root数 | 最大相対差 | baseline / ablation ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1.3, 1e-4 | Cartesian | 16 | 8,670 | 3,292 | 2.03e-16 | 27.194 / 26.834 |
| 1.3, 1e-4 | Cartesian | 64 | 8,670 | 3,292 | 4.16e-16 | 47.649 / 46.068 |
| 1.3, 1e-4 | polar | 16 | 8,670 | 3,314 | 2.54e-3 | 181.374 / 181.439 |
| 1.3, 1e-4 | polar | 64 | 8,670 | 3,314 | 3.80e-4 | 468.670 / 468.403 |
| 1.1, 1e-5 | Cartesian | 16 | 3,781 | 1,534 | 3.20e-16 | 24.242 / 23.925 |
| 1.1, 1e-5 | Cartesian | 64 | 3,781 | 1,541 | 1.48e-16 | 71.949 / 71.355 |
| 1.1, 1e-5 | polar | 16 | 3,781 | 1,536 | 9.54e-4 | 368.168 / 367.437 |
| 1.1, 1e-5 | polar | 64 | 3,781 | 1,536 | 7.89e-5 | 1484.244 / 1478.247 |

時間とroot数は総時間で選んだ各modeのmedian反復。相対差は同じ入力の3反復すべての最大値。
medianはmode間で別の反復を選び得るため、root数を同一epochの厳密な対数比較とは扱わない。

root数は約58–62%減った。Cartesianの差はこの集合では丸め誤差程度だが、polarはbaseline比で最大約0.254%変わる。
polarで差が出たepoch数は192 epoch中、順に105、125、62、75。独立参照を計算していないため、どちらの値が真値に近いかは未確定。
同じcount traversalを維持してもseed集合の省略で値が変わったことが、今回の観測結果である。原因をparity pinningや成分欠落のどちらか一方と断定しない。

Cartesianの総時間短縮は約0.8–3.3%、polarは約-0.04–0.4%。3反復の小さい測定であり、この程度の差から一般的な速度改善を主張しない。
判別式・fallback・seed生成の時間を差し引くと、完全rootの回数減だけでは大きな総時間改善にならない。

### 点判別式とprovenance

今回の点判別式は約1.02–1.08 µs/probe。power-of-two正規化だけでは目標の約0.5 µsに届いていない。前測定との数%の差は測定変動も含み、単独最適化の効果として確定しない。
shadowとbaselineの値は完全一致。baselineと既存buildも完全一致。直接1,700点とtimed probeの像数照合に不一致なし。
正式出力のsource manifestと測定後sourceのhash一致を確認した。

## 次の優先順位

1. polarのseed省略で変化した具体的epochについて、image領域の網羅性とrun登録・parity・seed順序への依存を分離する。単純なcount-only代表化は昇格しない。
2. 代表probeから供給する像位置と離散fillの到達性の条件を確定し、必要な補助seedを局所的に生成する。Cartesianの小集合の一致を全配置の保証に使わない。
3. nbinを下げるための境界残差・外側積分の局所評価を進める。積分時間が大半を占めるpolarでは特にこちらの利益が大きい可能性がある。
4. 判別式の係数の共通計算・geometry再利用・因子化は並行課題として残す。約0.5 µsの達成を前項の着手条件にしない。

本番default、nbin則、tolerance受理条件は変更していない。
