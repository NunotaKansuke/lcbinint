# 根数の符号判定から直接半径帯を渡す

branch `experiment/orbital-caustic-support`, HEAD `3c6bcd8a4ec40f8e4883b50cb52374c33e7d2337`。未コミット。既存のdirty changesは保持。

## 結果

角度四次式の根座標と画像seedを作らず、半径判別式の根なし区間と正確な不変量の符号から半径帯を作る経路を値・微分へ実装した。根分離の細分化は保証付き192-bit整数区間へ変更した。直接半径帯を先に使い、対称配置や不確定・未収束の場合は従来の192-node局所seed生成へ戻る。積分tolと勾配の有効性判定は変更していない。数学的な省略と拒否条件はDESIGN.md。

全体の大幅な高速化には届いていない。CPU cyclesでは値5.97–6.15%、scalar reverse3.02–3.32%の削減。実効クロック(cycles/CPU time)が変動し、cycles削減と実時間倍率が逆向きの条件: uniform/value, uniform/likelihood_reverse, paper_ld/value。安定した実時間速度改善や普遍的な最速を主張しない。研究ブランチでの測定結果として保持する。

## 通常API比較

KB230598 77,843時刻、18データセット、視差+Kepler LOM、float64、atol=rtol=1e-3、CPU0・OMP/BLAS/MKL各1 thread。JAX compile/warmupとI/Oを除外して同期。5回の順序回転・反転したペア測定。scalar reverseはprofile fluxを含む尤度+14パラメータ勾配。

倍率は各ペアの旧/新比の中央値。別々の秒中央値の商ではない。秒の中央値、cycles、instructions、全raw pairをJSONへ残す。

| LD | 計算 | 旧 秒中央値 | 新 秒中央値 | 実時間ペア倍率 | cyclesペア倍率 | 新LOM/static cycles |
|---|---|---:|---:|---:|---:|---:|
| uniform | value | 0.399882 | 0.412551 | 0.9419 | 1.0635 | 1.7783 |
| uniform | likelihood_reverse | 0.827920 | 0.852138 | 0.9915 | 1.0344 | 2.4290 |
| uniform | changing_q | 0.875761 | 0.853222 | 1.0285 | 1.0296 | 2.4308 |
| paper_ld | value | 0.358387 | 0.415662 | 0.9519 | 1.0656 | 1.8582 |
| paper_ld | likelihood_reverse | 0.817818 | 0.837949 | 1.0298 | 1.0312 | 2.3615 |
| paper_ld | changing_q | 0.845610 | 0.771479 | 1.0032 | 1.0233 | 2.3708 |

## 検証

- C++ ctest通過。既知の因数分解可能な四次式による2/4/0根・未確定符号の回帰検査を追加。
- 正確な角度根列挙との対照: completed=285 refused=48 exact angular count cells=2371。拒否条件は従来経路へ戻し、受理条件だけを全体認証とはしない。
- 独立VBM円盤+適応LD円環参照 210条件。最大正規化差 2.98421e-06。tight tol=1e-9と参照の最大差 2.7754e-11。
- 変更Jacobian時刻の全LD和集合 83時刻、4LD×14パラメータの3方向、step .01/.003/.001。tol=1e-3のADと値tol=1e-9の有限差分。best step誤差の最大 6.6036e-05、既定閾値2e-3以内。
- 全Python回帰/JAX: 554 passed, 3 skipped in 411.50s (0:06:51)
- 固定幅整数の包含・根区間照合: arithmetic enclosure passed; cases=333 bounded=297 exact_fallback=36 unresolved=35; all root boxes and endpoint signs identical。保存済み旧ソースを別実行ファイルにしても全333条件の根区間出力がbyte-identical。
- q変更時の尤度と14勾配: 28条件で全出力有限。
- 全77,843行の値収束、必要点のsupport flag、有効勾配を確認。support_certifiedはfalseのまま。HMC samplingやposteriorの検証は実施していない。

## 不採用にした案

粗い帯の中央を端点初期値にする案、正確な角度判別式の毎回計算、任意長版の直接半径帯による全面置換、任意長版での局所判定64-nodeへの短縮を試した。全体性能が悪化した案を既定へ残していない。各rejectedディレクトリへソース・ログ・比較結果を保存。固定幅化前の2.6%改善版はexact-plan-validated/へ検証済みソースとnativeを保存。189条件の限定診断での17–22%短縮を通常APIの速度として扱わない。

## 再現

source.json、input-hashes.json、compare.py/worker.py、validate.py、全raw comparisonを参照。--timing-onlyでC++/根数/速度、--checks-onlyで独立値/微分/全回帰の続きを実行できる。ソース・native・入力hashの同一性を検証。検証ファイルの退避でrouting.pyが一度欠けて停止したため、同一内容を復帰し、--finish-onlyで済んだ値/微分検査を確認して経路検査と全回帰を続行した。validation-checks.logとvalidation-finish.logに両方を残す。final-source/とfinal-native/を保存。this-task.patchは今回開始時点からの差分だけ。

| orbit | LD | methods | converged | support flags | certified | valid gradients |
|---|---|---|---:|---:|---:|---:|
| static | uniform | {'0': 76129, '1': 1573, '7': 141} | 77843 | 141 | 0 | 77843 |
| static | paper_ld | {'0': 76129, '1': 1575, '7': 139} | 77843 | 139 | 0 | 77843 |
| kepler | uniform | {'0': 76062, '1': 1357, '7': 424} | 77843 | 424 | 0 | 77843 |
| kepler | paper_ld | {'0': 76064, '1': 1364, '7': 415} | 77843 | 415 | 0 | 77843 |
