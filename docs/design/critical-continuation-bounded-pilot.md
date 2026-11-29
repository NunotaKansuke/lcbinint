# Critical continuationの限定pilotと打ち切り判断

**後続で打ち切り判断を撤回した。** 下記は初期の単純実装に対する結果であり、
追跡方式全体の評価ではない。費用の切り分け、改善版、連続phase enclosureは
[critical-continuation-and-phase-enclosure-report.md](critical-continuation-and-phase-enclosure-report.md)
を参照。

2026-10-12、既存branchのdirty source。`LCBININT_CRITICAL_CONTINUATION=1`
だけで有効になるproposalを追加した。通常経路と解像度法則は変更していない。

## 実装

既存phaseの4根から `i exp(i phi)/kappa'(z)` で予測し、最大8回Newton補正する。
非有限値、残差、重複rootを検査する。失敗時はそのphaseのquarticだけを解き直す。
以前のphaseとbranch列は保持する。quarticは4根をまとめて返す既存solverを使う。
残差閾値とroot間隔はnumerical guardであり、連続coverageの証明ではない。

## 結果と判断

5 geometry、各3repeat、3 epoch、Cartesian nbin16、caustic_bins1400。
baselineとproposalを別のfresh processで実行し、repeatごとにgeometryを変えた。
Release、OMP/BLAS1、geometry構築込みの`curve.info`時間。

- 45 epochの増光率差は0。
- 合計時間比は **1.1345**、個別比は **1.0784–1.2075**。
- 最初の同一processの比較はcache再利用で順番依存が出たため不採用。
  `pilot.json`はその不採用履歴、正式比較は`baseline.json`と`continuation.json`。

小さなpilotであり軌道運動の包括的benchmarkではないが、この実装を採用する
速度上の根拠はない。defaultへ昇格せず、追跡の細かな調整と全曲線certificateは
ここでは打ち切る。独立した実験switchとして残す。

成果物: `tests/diagnostics/results/recal2026/critical-continuation-20261012-v1/`。
実行script、正式比較JSON、summary、native SHA256、source snapshotを保存した。
project内の既存buildを更新し、software test suiteは実行していない。

## 本命へ進むための優先順位

1. 既存Bennett boundary model residualを、同じfillの境界位置・曲率・局所幅と
   合わせて評価する。既存の値を使い、nbin倍増による収束判定は使わない。
2. residualが扱うモデル誤差と、境界位置誤差、内部積分誤差、外側座標誤差を
   分ける。現行residualだけで厳密な受理上限とは呼ばない。
3. 安い局所指標を初期nbin選択に使う候補と、厳密上限を必要とする受理判定を
   分ける。未確定な境界run/cellだけ追加評価し、既存fill結果を保持する。
4. 限定したfold/cusp/grazingの保存入力で、独立reference誤差と総時間の対応を
   先に確認する。従来の99%法則とdefaultの変更はその後に判断する。

critical極値の直接探索と距離cacheは保留する。将来geometry構築が支配的だと
確認したworkloadに限定して再開し、今回のwarm-cache速度結果とは混同しない。
