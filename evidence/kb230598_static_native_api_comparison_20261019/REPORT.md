# KB230598: 最適化後の通常APIと他4実装の比較

## 結果

軽量化した通常のnative LightCurveを基準に、各系列の9反復の時間中央値から時間比を求め、18系列を等重みで集約した。以下は系列間中央値 [第1四分位, 第3四分位]。相手の時間/lcbinint時間なので、1超ならlcbinintのほうが速い。合計時間・点数重みは使わない。IQRは信頼区間ではない。同一イベントの観測系列であり、18の独立イベントではない。

| 実装 | LDなし | バンド別LDあり |
|---|---:|---:|
| lcbinint | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| vbm | 1.130 [0.511, 1.194] | 1.512 [0.722, 1.883] |
| autodiff_vbm | 1.104 [0.503, 1.158] | 1.313 [0.637, 1.593] |
| microjax | 9.328 [7.471, 11.824] | 9.639 [7.772, 13.243] |
| microlux | 8.517 [5.803, 9.250] | 72.693 [25.802, 77.125] |

## LD追加コスト

同じ系列・同じ反復番号のLDあり時間/なし時間を9回で中央値にし、その系列間中央値とIQRを示す。

| 実装 | LDあり/なし |
|---|---:|
| lcbinint | 1.005 [1.001, 1.010] |
| vbm | 1.270 [1.010, 1.618] |
| autodiff_vbm | 1.167 [1.098, 1.361] |
| microjax | 1.046 [1.038, 1.096] |
| microlux | 8.525 [7.850, 8.870] |

## 数値の比較

lcbinintに対する最大相対差。lcbinintを独立な真値とは扱わない。

| 実装 | LDなし | LDあり |
|---|---:|---:|
| lcbinint | 0% (77843/77843有限) | 0% (77843/77843有限) |
| vbm | 0.020967% (77843/77843有限) | 0.052881% (77843/77843有限) |
| autodiff_vbm | 0.020967% (77843/77843有限) | 0.4707% (77843/77843有限) |
| microjax | 0.0038417% (77843/77843有限) | 0.0035132% (77843/77843有限) |
| microlux | 0.017591% (77843/77843有限) | 0.76616% (77843/77843有限) |

全ライブラリ・全反復・両LDで有限だった共通系列は18/18。lcbinintの値は直前の通常API比較の最終値と全系列・両LDでbitwise一致し、共通の状態フラグも完全一致した。

## 物理モデル・公開API・計時境界

KB230598の実観測18系列・77,843時刻と既存の最良同時標本の静的7パラメータを使用。LOMと視差を両方外した。直前の通常API/JIT比較と同条件。以前の「LOMなし・視差あり」結果と混ぜない。再フィットはしておらず、この静的モデルがデータを同じ精度でfitするとは主張しない。

lcbinintはLightCurve(times, params)のnative通常呼出しで、追加のJAX設定やwarmup計画は使わない。VBMとautodiff-vbmはBinaryLightCurve、MicroLUXはbinary_mag、MicroJAXはmag_binary(backend="cpu")に静的軌跡を合成する。全実装で静的軌跡と増光率を計時内に含める。MicroLUX/MicroJAXの角度規約はalpha+piへ変換し、32点ゲートで一致を確認した。

各系列全体を一括入力。padding/chunking/外側の時刻ループなし。モデル構築、入力準備、返却値の解析、I/Oは計時外。JAX実装はjit済み公開APIの返却値を同期してから時計を止める。初回呼出し・コンパイルを別記録し、warmup後の定常9反復を比較。LD有無の順を交互にする。パラメータを固定した定常呼出しであり、推論処理全体の速度主張ではない。

CPU affinity 0、1 worker、OMP/BLAS1、float64、RSS 8GiB watchdog。指定できるAPIではatol=rtol=1e-3。MicroJAXの公開CPU規則には同じtol指定がない。LD係数はI=.5281、V/MOA-V=.70025、MOA-Red=.614175。

同じ要求tolでも達成精度が同じとは限らない。MicroLUXのLDは固定10円環で、LD精度をtolで保証しない。lcbinintの全域coverage認証も未実装。有限性・値の収束だけで独立精度やcoverageを認証しない。差の原因を今回新たに特定したという主張はしない。

## 来歴

solver/APIコードは変更していない。最終通常APIのnativeは65fc31bb672373093ec4d880522ce4e021934223a3e6593e7351b4f2dfcbb308に固定。共有myenvのeditable importは別checkoutを指すため、測定ではsource/nativeを明示してimportした。共有環境は変更していない。

inputs.json、common.py、worker.py、coordinator.py、gate.json、各shard/provenance.jsonに入力・import元・native/source hash・CPU・全反復時間を保存。各npzには全反復の値と観測時刻を保存。summary.json、timings.tsvは再計算なしにanalyze.pyから再生成できる。coordinatorは1 workerを順次起動し、条件ごとの完了ファイルで再開する。RSS/進捗を監視している。

## 完了・再開記録

全180条件、各9反復の計測・解析・入力配列照合・通常API値と状態の照合が完了。LCのvalue_convergedは両LDとも77,843/77,843。積分選択はLDなし141点、LDあり139点。support_certifiedは全点falseで、非積分点のfalseは積分失敗を意味しない。積分の全域coverage認証は引き続き未実装。

最初のツール接続がexit 143で終了し、管理プロセスが停止した。残存ワーカーを明示的に停止し、同じ再開可能出力先で完了済み162条件を保持して再開した。再開coordinatorはstart_new_session・stdin=/dev/nullで起動し、PPID=1と単一ワーカー・ログ進捗を確認した。未完了条件だけを実行し、計測済み条件は再計測していない。interruption_1.json、launcher.json、resume-verification.jsonに記録した。最終coordinator・ワーカーはいずれも終了済み。

全モジュールと他3リポジトリの123 source/nativeファイルの不変性を確認した。completion.json、provenance_checks.json、external-provenance.json、SHA256SUMSを参照。計測成功と独立な精度認証は区別し、scientific_accuracy_certified=falseを維持している。
