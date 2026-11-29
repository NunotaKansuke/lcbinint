# Polar探索の再試行と内部整備の最終検証

## 結論

前段で残った極端な2形状の数値失敗は、flood fillの探索予算切れだった。独立した事前計画C++実行で `discovery_map_budget`、100万評価、積分列0を確認した。初期グリッド2では同じ入力を計算できたため、総予算を維持したまま探索を再試行する処理を実装した。楕円近似や画像フラックスモデルの差し引きは使わない。

## 変更

- 初期半径グリッドが2より大きい場合、最初の探索に残予算の1/4を割り当てる。使い切ったら半径グリッド2で1回だけ再探索する。途中結果の領域を混ぜず、同じ画像種と新しい探索領域を使用する。
- 失敗した探索の評価回数も総予算へ計上。RAIIで一時的な予算上限と探索状態を戻す。最終的な総評価上限は従来どおり。
- 再試行で消費した評価数だけを理由に、残予算が十分な場合までSimpsonへ切り替えないようにした。通常求積を選ぶ条件は残予算が総予算の半分以上あること。両経路とも前段で追加した独立証人と誤差予算を維持。
- `discovery_retries` と `discovery_source_bins` をAPIへ追加。要求されたinitial_binsと、実際の探索解像度を区別できる。
- 探索でフラックス推定前に予算が尽きた場合、一般的な数値エラーではなく探索予算切れと分かる例外を返す。
- 2形状 × 3LD × 3要求精度の再試行回帰を追加。前段の内部監査と合わせ128チェック。

## 最終版の検証

| 対象 | 条件数 | 結果 |
| --- | ---: | --- |
| 内部契約・再試行・反例監査 | 128 | 失敗0 |
| API・解析極限等 | 34 | 失敗0 |
| 保存参照 | 798 | 全件達成、参照不確か3、偽の達成判定0 |
| 接触回帰 | 288 | 全件達成、偽の達成判定0 |
| 既存小規模入力 | 108 | 全件達成、偽の達成判定0 |
| 新規36形状 | 324 | 全件達成、例外/契約違反/偽の達成判定0 |
| 極端18形状（q/rho下限1e-6） | 162 | 161達成、1予算上限、例外/契約違反/偽の達成判定0、参照不確か12 |

既存と新規の積分検証合計1680条件。参照利用可1665条件、不確か15条件。不確かな条件の精度を確認済みとは扱わない。極端ケースの未達はfresh-15-1.0、要求1e-5、100万評価上限。失敗を隠して達成に変更していない。

## 参照値の切り分け

再試行後にfresh-15-0.0の1e-5要求でVBM参照との不一致を観測した。参照値だけを置換して通したわけではなく、別の50桁精度のレンズ像境界Green積分で確認した。

- fresh-0-0.0: 175993.09916848264、最終求積指標7.49e-6（絶対値）、警告なし、レンズ残差7.66e-51。
- fresh-15-0.0: 接触位置を独立に解き、t変換で積分した値178659.56259558053。1e-9と1e-10要求で一致、最終求積指標6.10e-7（絶対値）、警告なし、レンズ残差9.90e-43。

fresh-15の最初の未処理接触積分には警告があった。これを参照採用せず、接触処理後の2要求の結果を比較した。元のVBM参照、警告、最初の回帰失敗、再計算スクリプトと値を保存。高精度Newton、独立した五次多項式の構築・除算と物理画像数の確認を使用し、native画像は初期値としてのみ使った。

LD4入力のVBM参照も15秒の上限で1e-6/1e-8要求を試したが、厳しい要求がタイムアウトした。これらの12条件は参照不確かとして残す。数学的な証人反例の検出と、全パラメータ域の誤差証明は別物である。

## 完成の範囲と限界

前段の独立半径チェック、境界不確かさ、角度誤差内訳と最終判定の整合性、接触の通常経路への復帰、状態復帰に加え、探索失敗時の再試行と予算の一貫性を整備した。実装上の主要な残件はここで処理した。

Cartesianと同様に推定誤差APIであり、certified=false / complete_error_model=false / CALIBRATED=false。全入力域の数学的保証や未確定LD参照を解消したとは主張しない。固定予算で常に目標へ到達する保証もない。初期角度推定の保守性は速度改善の別課題。今回の最終版の速度測定、全ベンチマーク、6パネル図の更新は実施していない。

## 再実行

Python=/home/nunota/.miniconda3/envs/myenv/bin/python

- `python tests/diagnostics/recal2026/polar_internal_contract_audit.py --output tests/diagnostics/results/recal2026/polar-discovery-recovery-20261015/contracts-native-final.json --extreme-references tests/diagnostics/results/recal2026/polar-discovery-recovery-20261015/corrected-extreme-references-final.json`
- `python tests/diagnostics/results/recal2026/polar-initial-estimator-20261014/validate.py`
- `python tests/diagnostics/recal2026/polar_fresh_error_model_validation.py --name recovery-native-final-fresh-20261015 --geometries 36 --seed 202610151101 --references tests/diagnostics/results/recal2026/polar-quadrature-rework/witnessed-ld-independent-20261015/validation.json`
- `python tests/diagnostics/recal2026/polar_fresh_error_model_validation.py --name recovery-native-final-extreme-20261015 --geometries 18 --seed 202610151203 --q-min 1e-6 --rho-min 1e-6 --references tests/diagnostics/results/recal2026/polar-discovery-recovery-20261015/corrected-extreme-references-final.json`

最終ソース・nativeハッシュはidentity.json。先行ステージ済み変更を保持し、今回分はステージ・コミット・プッシュしていない。

保存結果: /rogue1_8/nunota/lcbinint/tests/diagnostics/results/recal2026/polar-discovery-recovery-20261015
