# Critical continuationの費用診断と連続phase enclosure

2026-10-12、`feature/boundary-error-and-discriminant-support` のdirty source。
初期の追跡実装を一つ試しただけで方式全体を打ち切った判断は撤回した。
今回はroot位置だけでなく、構築費用、実際の有限光源計算、連続区間の囲いを調べた。

## 遅かった原因と改善

初期版を計測したところ、通常geometryでquartic fallbackは初期phaseの1回だけ。
1400 phaseの4根に対してNewtonを約16,000回実行していた。
遅さの主因は不収束ではなく、同じpole分母での複素除算と微分評価の重複だった。
global assignmentの24通り探索も全phaseで実行していた。

改善版は以下を共有する。

- poleの逆数2個から `kappa`, `kappa'`, `kappa''` を一緒に計算する。
- 前phaseの微分を保存し、`dw/kappa' - kappa'' dw^2/(2 kappa'^3)` で2次予測する。
- 通常有限値での複素逆数を実ノルムから計算する。非有限値・ゼロ分母は拒否する。
- 各rootが前phaseの互いに離れた近傍内に留まるときは、branch番号を保持する。
  それ以外のphaseは既存のglobal assignmentを使う。
- Newtonの停止条件と残差guardは初期版と同じ。許容誤差を緩めていない。

Newton反復は約11,000–12,000回へ減った。9 geometry、各5repeatの1400 phase
最終nativeの測定では、critical curve構築の中央値合計は **21.4%短縮**。
個別には約18–27%短縮、baselineとのsample集合距離は最大約2.2e-15。
critical residual `||kappa|-1|` は最大約2.9e-15だった。
branch長の不一致はない。これは連続coverageの証明とは別の数値的比較である。

粗い32/64/128/256 phaseでは利益が安定しなかった。512 phaseの9 geometry、
7repeatも確認し、実験switchを有効にしても512未満ではquartic経路を使う費用gateを
設けた。通常設定は1400 phase。費用gateは精度の受理条件ではない。

## 有限光源計算の比較で見つけた入力生成の問題

最初の比較ではcandidateのcausticからcandidateの光源座標も生成していた。
branch平均の僅かな違いが対称な軌道の `u0` を変え、増光率差が最大約6.5e-4になった。
この比較を実装の精度差として受理していない。baselineのgeometryから両側の入力を
生成するように直し、入力JSONの完全一致を比較の条件に加えた。

正式比較は5 geometry × Cartesian/polar × nbin16/64 × 3repeat × 16epoch ×
3workload。各modeは別のfresh processで実行し、両側とも既存critical-seed削減、
caustic-factor filter、seed非依存polar grid、geometry outer guardを使用する。

- cold: geometry構築と16epochの評価を含む。
- warm: 同geometry・異なるsource trajectoryでwarmupし、構築を含まない。
- changing: 16epochを別々に呼び、各epochでseparationを変える。

changingはcacheが失効するworkloadであり、実際のorbital motionモデル全体の
benchmarkではない。wrapperの呼び出し費用も含む。同じworkloadのbaseline/candidateを
比較する。以前のseed削減の速度率とは入力が異なるので足し合わせない。
最終値は `critical-continuation-lightcurve-20261012-v3/summary.json` に記録する。

最終nativeでの **2,880 epoch/modeは全値が完全一致**した。workloadごとの中央値時間を
合計したcandidate/baseline比は cold **0.9936**、warm **0.9994**、changing **0.9377**。
従ってchangingでは追加で **6.2%短縮**、固定geometryの総時間はほぼ同じである。
changingの内訳はCartesian **12.3%短縮**、polar **4.2%短縮**。
quartic要求はcoldで84,000→60、changingで1,344,000→960。
これはsupport probeのquintic削減とは別のcounterであり、区別して記録する。

## 連続phaseの囲いを実装した

`critical_phase_enclosure.hpp` は、各phase区間と4個のroot proposalについて、
poleを含まない互いに離れたdiskを作り、区間全体で

`R + delta_phi + H*r^2/2 < A*r`

をoutward intervalで判定する。`R`はanchor phaseでの残差の上限、`A`は
`|kappa'|`の下限、`H`はdisk内の`|kappa''|`の上限である。
`H <= 6*m1/d1^4 + 6*m2/d2^4` とpoleまでの距離下限を使う。

Rouchéの定理により、成立するdiskにはその区間の全phaseでrootが一つある。
4つのdisjoint diskでdegree-four numeratorの全rootを覆う。
phaseのsin/cosはlibm値をそのまま保証とせず、piの区間とTaylor和・剰余で囲む。
既存OutwardIntervalと同じIEEE arithmeticの前提が必要で、対応しないrounding modeは
未確定として返す。

さらにdisk全体のlens mapを区間評価し、source-planeのrectangle enclosureも返す。
これは点列のsecond differenceを連続補間誤差とみなす方式ではない。

### 未確定区間だけ追加する診断

64 phase区間から始め、未確定区間だけ二分する。左端のroot proposalは再利用し、
新しい中点のphaseだけquarticを要求する。確定済みdiskとsource rectangleは保持する。
phase区間の長さを有理数で足し、確定・未確定を合わせたpartitionが全周を覆うことを
確認した。深さ8で未確定な区間は失敗として残し、捨てない。

| s | q | phase求解要求 | 追加要求 | 確定区間 | 未確定区間 |
|---|---|---:|---:|---:|---:|
| 1.3 | 1e-4 | 75 | 11 | 75 | 0 |
| 1.1 | 1e-5 | 88 | 24 | 88 | 0 |
| 0.6 | 0.3 | 80 | 16 | 80 | 0 |
| 1.0 | 1.0 | 64 | 0 | 64 | 0 |
| 2.0 | 0.1 | 69 | 5 | 69 | 0 |
| sqrt(1/2) | 1.0 | 116 | 52 | 111 | 5 |
| 2.0 | 1.0 | 90 | 26 | 87 | 3 |

通常5 geometryでは全周のcritical root tubeが確定した。
topology transitionの2 geometryではmultiple root近傍が未確定のまま残る。
ここはsimple-root diskを細かくするだけでは完成せず、局所root clusterの囲いが必要。

診断のproposal取得と証明を含むPython wall timeは約0.9–1.7ms/geometryだった。
これはnative curve構築時間と計測範囲が異なり、そのまま速度比較しない。
全1400区間を一律に証明する診断は約10ms以上かかるため、hot pathへ入れていない。

70桁の独立rational lens equationで、確定区間内の4つのphase offsetを検査した。
2,512 root/caustic-point checkで、root diskとsource rectangleの逸脱は0だった。
sampling一致は数学的論拠の代用ではなく、実装を反証するための限定auditである。

## 現在の受理範囲と次の作業

速いcontinuationは `LCBININT_CRITICAL_CONTINUATION=1` の実験経路。
失敗phaseのquarticだけを追加し、それ以前のphase/branch/cache結果を捨てない。
quartic fallback自体は既存solverの4根をまとめて返すAPIで、部分deflationは未実装。

phase enclosureとadaptive repairは診断用。通常geometryでcontinuous critical curveを
囲めても、光源円盤に入る全区間からseedを選べた保証と、離散格子上の到達性は
まだruntimeの受理条件へ接続していない。標準経路を変更しない。

source rectangle集合は、将来のcaustic距離下限とLipschitz cacheにも使える。
未確定phaseがあるgeometryでは、そのrectangle集合だけで全causticの距離下限を
受理してはいけない。cusp/grazingのsource-disk分類とcluster proofが残る。

初期版の悪化は方式全体の限界ではなく、実装の重複計算が原因だった。
今回の範囲で利益と限界を確認できたので、次は既存Bennett boundary residualと
境界位置・曲率・局所幅を使う解像度/誤差推定へ進む。continuous support proofを
完成したと扱ったり、ここだけでnbin法則を下げたりはしない。

## 成果物と再現

`tests/diagnostics/recal2026/` の以下のdiagnostic moduleを使う。

- `critical_continuation_audit`: 構築時間、quartic/反復の内訳、root集合比較。
- `critical_continuation_lightcurve_audit`: 同一入力のcold/warm/changing比較。
- `critical_phase_enclosure_audit`: 全1400区間の診断と70桁spot audit。
- `critical_adaptive_enclosure_audit`: 確定済み区間を保持した局所追加とsource囲い。

成果物は `tests/diagnostics/results/recal2026/critical-continuation-*` と
`critical-{phase,adaptive}-enclosure-*`。初期版、入力不一致版、不利な粗い設定も保持する。
最終buildはproject内 `build-boundary-support`、Release/GCC11.5、Python3.10、
OMP/BLAS1。source snapshotとnative SHA256を保存する。software test suiteは実行していない。

最終native SHA256は `b7cae503478d97029a6d32bcbf96f584849ef0e87d4b15d1e0aa8965cc48f45e`。
`critical-continuation-final-20261012-v1`、`critical-continuation-lightcurve-20261012-v3`、
`critical-adaptive-enclosure-20261012-v2` は同じnativeで測定した。
最終source/環境manifestは各directoryの`final-source-manifest.json`に同梱する。
