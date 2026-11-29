# 実イベントKB230598での結果

**現行の公開APIを使う今回の測定では、系列間中央値でautodiff-vbmが最速だった。** 視差とKepler軌道を保った元チェーンの最良同時標本を固定し、18系列・77,843観測時刻で実施。再フィット・NUTSなし。LDなし／バンド別linear LDあり、各条件7反復、CPU0・float64。全252条件が完了し、全5実装の全点・全反復が有限だった。

## 公開増光率API: 同じ時刻別幾何での実行時間倍率

autodiff-vbmの時間を1として、各観測系列内で時間中央値の比を計算し、18系列間の中央値を取った。大きいほど時間がかかる。合計時間や観測点数による重み付けはしていない。四分位範囲と全系列の結果はREPORT.md、summary.json、timings.tsvに保存。

| 実装 | LDなし | バンド別LDあり |
|---|---:|---:|
| autodiff-vbm | 1.00 | 1.00 |
| VBMicrolensing | 1.13 | 1.33 |
| MicroLUX | 9.74 | 47.94 |
| lcbinint | 25.52 | 17.69 |
| MicroJAX | 124.27 | 96.09 |

ここでは、公開BinaryLightCurveKeplerで準備した各時刻の光源位置・連星間隔を全実装へ同一に渡した。**幾何計算は計時外**、増光率APIの呼び出しと同期は計時内。視差・軌道を外した静的モデルではない。

lcbinintの現行公開FFIは連星間隔をscalarで受け取るため、時刻別sをJAX lax.mapで公開APIへ1点ずつ渡した。MicroJAXも同じ制約があり1点ずつ。MicroLUXとautodiff-vbmは時刻別sの配列を受け取れる。公式VBMの幾何固定表はBinaryMag2をPythonから各点で呼ぶ。このscalar/batch・FFI境界とモデル準備の差を含んだAPI実行時間であり、積分kernel固有の速度が上表の倍率だけ違うと解釈しない。LCを静的比較で速かったという理由で有利な特殊経路へ置き換えてはいない。

## 軌道・視差計算も含む通常の全モデルAPI

公式VBMとautodiff-vbmのBinaryLightCurveKeplerも別に測定した。系列ごとのVBM / autodiff-vbm時間比の中央値は、LDなし1.017倍、LDあり1.182倍。LDなしでは両者はほぼ同等、LDありでは中央値でADが速いが、IQRは0.961–1.426倍で系列依存がある。

lcbinintの通常LightCurveは現状、視差＋Keplerをこの新しい代数境界backendへ直接通せない。従って上の全5実装表を、そのまま全モデルLightCurveの置換性能やMOASARC/HMCの速度と解釈しない。既存統合版への移植は今回行っていない。

## 値の一致と追試

全て有限だったが、同じ要求tolが同じ達成精度を保証するわけではない。APIで指定可能なものはatol=rtol=1e-3、MicroJAXは公開CPUの固定設定。

LCを分母にした最大相対差:

| 比較先 | LDなし | LDあり |
|---|---:|---:|
| VBM | 0.0292% | 0.0551% |
| autodiff-vbm | 0.0292% | 0.6847% |
| MicroJAX | 0.00383% | 0.00350% |
| MicroLUX | 0.0182% | 0.7489% |

LCは独立な真値ではない。計測終了後、AD/MicroLUX/MicroJAXとのLD最大差の3点を選び、LC・AD・公式VBMを1e-3,1e-5,1e-7で追試した。

- ADの最大差点 KMTA02_I, t=10052.280623: LCは5.35829922、loose ADは5.32161154。tol=1e-7のADは5.35829925となりLCに近づく。
- MicroLUXの最大差点 KMTC03_V, t=10063.790305: MicroLUX保存値28.75976623、LC28.54598690、strict AD28.54598730。MicroLUXの値を参照にする根拠は得られなかった。今回はMicroLUXの円環数・sampling容量を増やす追加実験までは行っていない。
- MicroJAXの最大差点 KMTA02_I, t=10053.24991: loose LC2.33840586に対しMicroJAX2.33848762。strict LC2.33848762、strict AD2.33848762となる。LC側も粗い許容誤差による差を持つ。

3点のstrict LCはvalue_converged=true、support_certified=false。全域coverage認証が完了したわけではない。測定順位は要求設定におけるAPI実行時間であって、独立に同精度が保証された結果の順位ではない。厳しいtolでの全系列の速度順位は今回測っていない。

## 完了・来歴

- 全252条件・各7サンプルを検証。全18系列が全実装・両LDで有限。反復値の相対変動は0。
- 実装ソース・nativeを変更せず、固定済み外部123ファイルのhash一致を確認。LC nativeも従来と同じhash。
- 始めに32点で公式VBM対ADの軌道幾何が約1.4e-12以下で一致することを確認。
- 速度図の表示、数値診断、全shardとmanifestの整合性を確認。コーディネータ・workerは終了。
- 元イベント、統合版、パラメタリゼーション研究、solver実装は変更していない。

再現方法と境界条件はREPORT.md、測定コードはworker.py、coordinator.py、入力はinputs.jsonとgeometry/、全数値と生タイミングはshards/。追加追試はdisagreement_checks.json。生成図はspeed_ratios.png/pdf（相手 / LC時間、1超ならLCが速い）で、上の表とは比の基準と方向が異なるので軸を参照する。
