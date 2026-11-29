# Polar内部整備の引き継ぎ

# Polar内部の整備と検証

## 今回の変更

- 入れ子の3/7点半径求積に、節点と異なる x=±1/3 の実写像評価を追加。7点の補間と照合し、残差を誤差予算へ加える。細分化中も実測値を再利用する。楕円近似・解析的な画像モデルの差し引きは使わない。
- 計算予算を抑えた場合のSimpson経路にも、区間の1/3・2/3位置の実測チェックと丸め誤差の下限を追加。
- Simpson経路の内部に残っていた、到達しないGK15分岐を削除。
- 最終角度誤差を、非負の報告内訳の合計へ統一。最終達成判定が、APIで報告する誤差予算を上回らないよう再確認する。厳しい要求で累積置換の丸め差が生じることを確認して修正した。
- 予算・深さ上限、停止理由、状態復帰、反射対称性、初期角度解像度の変更、LDの非正規化フラックスの線形性を確認する回帰監査を追加。

## Cartesianとの対応

| 要素 | Polarの状態 |
| --- | --- |
| 初期領域探索 | 既存flood fill、中心画像と独立した探索証人を保持 |
| 半径境界 | レンズ写像の内外符号でブラケットを確認し、境界位置の不確かさを誤差に加算 |
| 半径適応 | Uniformは面積の解析式、LDは独立チェック付き求積。上限で残る誤差を消さない |
| 角度適応 | 節点を保持し、Booleと高次積分の差を使用。次数を揃えた比較条件を保持 |
| 接触・分岐 | 孤立接触のt変換、複数画像・不整合接触の通常経路への復帰を保持 |
| 資源上限 | 達成扱いと停止理由を整合させ、予算・深さ上限を超えないことを検証 |
| 最終誤差 | 角度内訳の合計 + 半径誤差で報告・達成判定を一致 |
| 保証 | 両APIとも推定誤差。certified=false / complete_error_model=falseを保持 |

これは実装上の対応表であり、全入力域でCartesianと同等の科学的検証が終わったという宣言ではない。

## 最終版の検証

| 検証 | 結果 |
| --- | --- |
| 資源・精度契約、回復、対称性など | 110チェック、失敗0 |
| 既存API | 34チェック、失敗0 |
| 保存済み参照 | 798条件、参照利用可795・不確か3、偽の達成判定0 |
| 接触回帰 | 288条件、偽の達成判定0 |
| 以前の小規模ケース | 108条件、偽の達成判定0 |
| 新規36形状（seed=202610151101） | 324条件、すべて参照安定・達成、精度超過/例外/契約違反0 |
| 極端な18形状（seed=202610151203、q/rho下限1e-6） | 162条件、144結果・18例外、参照不確か12、偽の達成判定0 |

極端ケースは検証プログラムがexit 18で終了している。全通過と扱わない。2形状 × 3LD × 3要求精度で `binary_ray_shooting failed numerically` が発生。以前のPolarバイナリでも6LD入力を1e-3で照合し、同じ例外を確認した。同じ2形状のUniformをCartesianで確認すると、既定の予算で `adaptive lattice evaluation budget exhausted` となった。停止理由は異なるため、共通の根原因とは断定しない。これは今回の求積変更で新たに発生した例外ではないが、Polarの適用域の制限として残る。

参照は独立VBMの1e-7/1e-9要求での安定性を確認した値。安定性は厳密な誤差保証ではない。初回の上限テストでは1e-10要求を粗い保存参照に比較して2件の失敗を記録した。参照精度が不十分な比較だったため、1e-10のケースは予算・深さ・内部判定の整合性のみを検査する。元の失敗ファイルも保存した。

## 誤差推定の反例

U_7の根に置いた7点（3点はその部分集合）に対し g(x)=1+U_7(x)^2 は両求積則でπ/2となる。しかし sqrt(1-x²) 重みの真の積分はπである。追加した非入れ子の証人はこの不一致を検出する。この反例は求積則の数学的監査であり、物理レンズの入力例ではない。また2つの証人で任意関数の見落としを完全に排除できるという主張でもない。

## 残る限界

CALIBRATED=false。厳密な全域誤差保証、全トポロジーの完全性証明、広いパラメータ域の再校正は未完了。初期角度推定の保守性も残るが、今回の目的は速度向けの係数緩和ではなく、内部契約の整備と検証。独立チェック追加後の速度は再測定していない。前段の5〜7%改善を最終版の速度として引用しない。

## 再実行

Python: /home/nunota/.miniconda3/envs/myenv/bin/python

- `python tests/diagnostics/recal2026/polar_internal_contract_audit.py --output tests/diagnostics/results/recal2026/polar-internal-completion-20261015/contracts-final-accounting.json`
- `python tests/diagnostics/results/recal2026/polar-initial-estimator-20261014/validate.py`
- `python tests/diagnostics/recal2026/polar_fresh_error_model_validation.py --name witnessed-ld-accounting-final-20261015 --geometries 36 --seed 202610151101 --references tests/diagnostics/results/recal2026/polar-quadrature-rework/witnessed-ld-independent-20261015/validation.json`
- `python tests/diagnostics/recal2026/polar_fresh_error_model_validation.py --name witnessed-ld-extreme-final-20261015 --geometries 18 --seed 202610151203 --q-min 1e-6 --rho-min 1e-6 --references tests/diagnostics/results/recal2026/polar-quadrature-rework/witnessed-ld-extreme-20261015/validation.json`

今回の変更はincと新規監査スクリプト。既存ステージ済み変更は保持。コミット・プッシュは実施していない。

詳細結果: /rogue1_8/nunota/lcbinint/tests/diagnostics/results/recal2026/polar-internal-completion-20261015
