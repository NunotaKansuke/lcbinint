# 画像根の局所再利用と必要なコースティック距離だけの証明

## 結果

通常LightCurveの値・勾配の両方へ反映。既存実験ブランチの未コミット変更で、元の並行作業は保全。許容誤差、精度、support_certifiedの意味は変更していない。

## 実装

- point_source_magnifier.cpp: 前の根を使う前に、predictorと同じ光源距離0.25、連星間隔変化0.01*(1+abs(a))、質量変化0.01、レンズフレームの同一側を検査。大きな飛びは既存cold解法へ直接進む。中心画像・画像候補・バッチで共有し、近傍の再利用を残す。warmのVieta/物理残差検査を維持。
- finite_source_magnifier.cpp: 動的連星の連続包囲に対し、10rhoを証明してから3rhoへ戻る二重探索を、max(3,hex_threshold)*rhoの1回の証明へ変更。ディスク全体のコースティック非交差を証明し、実際に得られた距離下限を従来の近似誤差安全率へ渡す。
- 小さい距離下限はsafety=max(1,30*(hex_threshold*rho/d)^3)を大きくし、同じ誤差見積りに対する判定を厳しくする。小さいrhoでsafety=1となる既存規則も維持。証明自体の成功/予算消費が変わるため、選択経路が全て不変または一方向にのみ変わるとは主張しない。
- tests/unit/test_core.cpp: 近傍再利用、大きな光源/レンズ変化でのcold選択、非局所バッチとcold値の一致を追加。

## 通常API比較

KB230598 77,843時刻、18dataset、視差+Kepler LOM、static比較、uniformとバンド別linear LD、float64、atol=rtol=1e-3、CPU0、OMP/BLAS/MKL各1計算thread。JAX compile/warmup/I/O除外・同期。値はNumPy入力の通常LightCurve、scalar reverseは同じLightCurveをJAXのprofile-flux尤度からreverseし14パラメータの勾配を得る。変更前nativeと候補を別プロセスにロードし、同時に計算せず5反転/回転ペアで測る。倍率は各ペアの旧/新比の中央値。

| LD | 計算 | 新 秒中央値 | 実時間倍率 | cycles倍率 | 新LOM/static cycles | 新LOM/static 実時間 |
|---|---|---:|---:|---:|---:|---:|
|uniform|value|0.250869|1.1663|1.1651|1.5421|1.5240|
|uniform|likelihood_reverse|0.595212|1.2971|1.3099|1.8476|2.0438|
|uniform|changing_q|0.662133|1.2769|1.2971|1.8652|1.9019|
|paper_ld|value|0.296381|1.2110|1.1792|1.5961|1.5642|
|paper_ld|likelihood_reverse|0.671188|1.1986|1.2594|1.8766|2.0241|
|paper_ld|changing_q|0.604106|1.1198|1.2593|1.8753|2.1356|

staticのcyclesは全条件で約0.994–1.001倍、ほぼ同等。LOMの値は約14–15%、勾配は約21–24%のcycles削減。実時間とcyclesを区別する。固定パラメータの勾配LOM倍率はcyclesで1.85–1.88、実時間では2.02–2.04。qを変える条件の実時間は最大2.14で、LOM実時間2倍以下を一律達成とはしない。

## 段階別の確認

gate-comparison2.jsonは画像根の局所再利用だけの段階。この時点でLOM勾配cyclesがuniform1.196倍、LD1.141倍、値はほぼ同等。続く距離証明の省略で値にも改善が出た。別測定の比を厳密な費用分解として足さない。

tree-profile/は変更前の通常APIへの追加計測コピーで、製品コードではない。uniformの1回でmoving phase cover44,992回、exact phase cover98,194回、tree generation更新1,135回。値の約8%/13%が各phase cover、約7%/3%が残りのtree traversalにあった。計測オーバーヘッドを含む概数。保存済み変更前出力と全配列bit一致。証明に要求する距離を必要以上に鋭くしない方針をこの観測から選んだ。

## 数値検証

- 独立VBM uniform円盤+適応LD円環 346条件。旧版との変化が大きい時刻、既存難条件、分散/乱数サンプルを含む。最大正規化誤差 1.99135e-05、要求tol1e-3以内。tight tol1e-9と参照の最大差 2.77747e-11。
- 159時刻、4LD、14パラメータの3方向、3有限差分step。AD tol1e-3、値tol1e-9。best-step相対誤差の最大 0.000306715、既定2e-3以内。
- rho微分の差が最大の4ケースを独立VBMで直接有限差分。最大best-step正規化差 1.65166e-08。旧point近似のrho微分0から最大0.400847へ変わった点も、独立参照0.400848と一致。ここを単なる出力不一致として隠さない。
- q変更 28条件の尤度と14勾配が有限。全77,843時刻で値収束と勾配有効フラグを確認。support_certifiedはfalseのまま。
- C++ ctestと新しい根再利用回帰を通過。Python/JAX: 554 passed, 3 skipped in 493.33s (0:08:13)
- 最終ソース/nativeのhash固定と検証終了時の不変性をverified.jsonで確認。

全イベント・全パラメータ領域での独立精度認証、HMC samplerの収束認証は今回の範囲に含まない。

## 再現と保全

before.jsonとbaseline-native/は開始時点。point-before.cpp/finite-before.cpp、this-task.patchは今回の変更だけ。gate-native/は根再利用のみの段階。final-source/、final-native/、final-source.jsonが採用候補。compare.py/worker.py、comparison2.jsonに全raw pairとcounter coverage。validate.py、独立値・rho/方向微分・q/経路の各gate、full-tests.logに検証結果。CPU/thread/TMPDIRを維持し、数値ジョブは逐次実行する。
