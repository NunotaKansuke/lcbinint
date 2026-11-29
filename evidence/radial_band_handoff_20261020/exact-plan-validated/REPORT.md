# 根数の符号判定から直接半径帯を渡す

branch `experiment/orbital-caustic-support`, HEAD `3c6bcd8a4ec40f8e4883b50cb52374c33e7d2337`。未コミット。既存のdirty changesは保持。

## 結果

角度四次式の根座標と画像seedを作らず、半径判別式の根なし区間と正確な不変量の符号から半径帯を作る経路を値・微分へ実装した。局所seed判定は従来の192-node予算で残し、未解決ケースにだけ新方式を使う。積分tolと勾配の有効性判定は変更していない。数学的な省略と拒否条件はDESIGN.md。

全体の大幅な高速化には届いていない。CPU cyclesでは値約2.6%、scalar reverse約1.3–2.2%の削減。実時間はCPU周波数の変動が大きく、特にuniform reverseではcycles削減と実時間速度比が逆向き。安定した実時間速度改善や普遍的な最速を主張しない。研究ブランチでの測定結果として保持する。

## 通常API比較

KB230598 77,843時刻、18データセット、視差+Kepler LOM、float64、atol=rtol=1e-3、CPU0・OMP/BLAS/MKL各1 thread。JAX compile/warmupとI/Oを除外して同期。5回の順序回転・反転したペア測定。scalar reverseはprofile fluxを含む尤度+14パラメータ勾配。

倍率は各ペアの旧/新比の中央値。別々の秒中央値の商ではない。秒の中央値、cycles、instructions、全raw pairをJSONへ残す。

| LD | 計算 | 旧 秒中央値 | 新 秒中央値 | 実時間ペア倍率 | cyclesペア倍率 | 新LOM/static cycles |
|---|---|---:|---:|---:|---:|---:|
| uniform | value | 0.386906 | 0.416051 | 1.0203 | 1.0262 | 1.8478 |
| uniform | likelihood_reverse | 0.621868 | 0.734746 | 0.8522 | 1.0129 | 2.4552 |
| uniform | changing_q | 0.875958 | 0.795925 | 1.1006 | 1.0112 | 2.4573 |
| paper_ld | value | 0.472414 | 0.450020 | 1.0276 | 1.0263 | 1.9430 |
| paper_ld | likelihood_reverse | 0.774399 | 0.849812 | 1.0163 | 1.0228 | 2.3920 |
| paper_ld | changing_q | 0.866169 | 0.671046 | 1.1212 | 1.0134 | 2.4017 |

## 検証

- C++ ctest通過。既知の因数分解可能な四次式による2/4/0根・未確定符号の回帰検査を追加。
- 正確な角度根列挙との対照: completed=297 refused=36 exact angular count cells=2455。拒否36条件は従来経路へ戻し、受理条件だけを全体認証とはしない。
- 独立VBM円盤+適応LD円環参照 175条件。最大正規化差 2.98421e-06。tight tol=1e-9と参照の最大差 2.81315e-11。
- 変更Jacobian時刻の全LD和集合 60時刻、4LD×14パラメータの3方向、step .01/.003/.001。tol=1e-3のADと値tol=1e-9の有限差分。best step誤差の最大 5.9121e-05、既定閾値2e-3以内。
- 全Python回帰/JAX: 554 passed, 3 skipped in 416.53s (0:06:56)
- 全77,843行の値収束、必要点のsupport flag、有効勾配を確認。support_certifiedはfalseのまま。HMC samplingやposteriorの検証は実施していない。

## 不採用にした案

粗い帯の中央を端点初期値にする案、正確な角度判別式の毎回計算、直接半径帯による全面置換、局所判定64-nodeへの短縮を試した。全体性能が悪化した案を既定へ残していない。各rejectedディレクトリへソース・ログ・比較結果を保存。189条件の限定診断での17–22%短縮を通常APIの速度として扱わない。

## 再現

source.json、input-hashes.json、compare.py/worker.py、validate.py、全raw comparisonを参照。--timing-onlyでC++/根数/速度、--checks-onlyで独立値/微分/全回帰の続きを実行できる。ソースとnative hashの同一性を検証。final-source/とfinal-native/を保存。this-task.patchは今回開始時点からの差分だけ。

| orbit | LD | methods | converged | support flags | certified | valid gradients |
|---|---|---|---:|---:|---:|---:|
| static | uniform | {'0': 76129, '1': 1573, '7': 141} | 77843 | 141 | 0 | 77843 |
| static | paper_ld | {'0': 76129, '1': 1575, '7': 139} | 77843 | 139 | 0 | 77843 |
| kepler | uniform | {'0': 76062, '1': 1357, '7': 424} | 77843 | 424 | 0 | 77843 |
| kepler | paper_ld | {'0': 76064, '1': 1364, '7': 415} | 77843 | 415 | 0 | 77843 |
