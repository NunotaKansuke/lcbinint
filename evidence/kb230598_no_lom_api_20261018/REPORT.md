# KB230598: LOMなしの一括公開API比較

測定完了=True、条件180/180。18系列・77,843点、各7反復、1 CPU、float64。元チェーンの同じ最良同時標本を使い、LOMだけを外してsを固定した。視差は保持。再フィット・NUTSなし。LOMなしモデルが観測を同じ精度でfitするという主張ではない。

## 公開APIと計時境界

各系列の実際の全時刻を一回で渡す。外側の時刻ループ、JAX lax.mapによる1時刻API反復、chunking、paddingは使わない。各実装の内部schedulerや積分ループはその公開APIの通常動作。

VBMとautodiff-vbmはBinaryLightCurveParallax。LCはbinary_algebraic_boundary_batch_ffi、MicroJAXはmag_binary(backend="cpu")、MicroLUXはbinary_mag_from_trajectory。後3者はpublic BinaryLightCurveParallaxの返す軌跡を共通利用するJIT関数に合成。不要なAD増光率出力は除去され、optimized HLOでADのFFI custom callが含まれないことを32点の両LDで確認した。LCの最適化済みHLOには単一のLCバッチFFIがある。

全実装で視差による軌跡計算と増光率を計時内に含める。model構築、host/device入力準備、返却値の解析は計時外。JAX出力は同期してから時計を止める。モデルパラメータは固定した定常再呼び出しで、内部cache再利用を含む。各系列の初回呼び出しを別記録し、追加warmup1回の後、LD有無を交互順で7回測定。系列間でJAX cacheを解放して実点数ごとの実行プログラム保持メモリを制限した。

指定可能なAPIではatol=rtol=1e-3。MicroJAXの公開CPU APIは固定規則で要求tolを指定できない。LDなしと実バンド別linear係数 I=0.5281,V/MOA-V=0.70025,MOA-Red=0.614175。

## 実行時間倍率（autodiff-vbm=1）

各系列の7回の時間中央値から比を取り、その系列間中央値 [第1四分位,第3四分位] を示す。1より大きいほど遅い。合計時間・点数重みを使わず18系列を等重みとする。同一イベントの系列であり18の独立イベントではない。IQRは系列間の広がりで、信頼区間ではない。

| 実装 | LDなし | バンド別LDあり |
|---|---:|---:|
| vbm | 1.04× [1.02, 1.04] | 1.14× [0.957, 1.22] |
| autodiff_vbm | 1× [1, 1] | 1× [1, 1] |
| lcbinint | 1.15× [1.05, 2.19] | 1× [0.761, 1.56] |
| microjax | 7.19× [6.94, 7.82] | 7.06× [5.37, 7.41] |
| microlux | 7.74× [7.6, 7.93] | 50.8× [47.2, 58.6] |

全5実装・両LD・全反復が有限の共通系列数: 18/18。共通集合の倍率もsummary.jsonに保存。

## lcbinintを基準にした倍率

相手の時間 / LC時間。1超ならLCが速い。

| 相手 | LDなし | LDあり |
|---|---:|---:|
| vbm | 0.896× [0.466, 0.999] | 1.17× [0.697, 1.38] |
| autodiff_vbm | 0.866× [0.456, 0.952] | 0.998× [0.648, 1.32] |
| microjax | 6.76× [6.56, 8.91] | 6.96× [6.73, 10.1] |
| microlux | 6.74× [4.97, 7.53] | 58.2× [26.1, 62.8] |

## LD追加コスト

同じ反復番号のLDあり/なし時間比を7回の中央値とし、さらに系列間中央値とIQRを算出。

| 実装 | LDあり / なし |
|---|---:|
| vbm | 1.26× [1.02, 1.62] |
| autodiff_vbm | 1.16× [1.1, 1.33] |
| lcbinint | 1× [1, 1.01] |
| microjax | 1.04× [1.04, 1.09] |
| microlux | 8.58× [7.89, 8.87] |

## 値の診断

LCに対する相対差であり、LCを真値とは扱わない。

| 実装 | LDなし・有限点数／最大相対差 | LDあり・有限点数／最大相対差 |
|---|---:|---:|
| vbm | 77843/77843; 0.02005% | 77843/77843; 0.05281% |
| autodiff_vbm | 77843/77843; 0.02005% | 77843/77843; 0.4716% |
| lcbinint | 77843/77843; 0% | 77843/77843; 0% |
| microjax | 77843/77843; 0.003883% | 77843/77843; 0.003551% |
| microlux | 77843/77843; 0.01708% | 77843/77843; 0.766% |

同一要求tolは同一達成精度を保証しない。LCの全域coverage認証は未実装。MicroLUXのLDは固定10円環。有限性・value convergenceだけで全域網羅性や独立精度を認証しない。

## 来歴と再現

inputs.jsonは前の実イベント比較と同じ観測ファイルのhash・モデル標本を指し、vbm_vectorを9パラメータへ切り詰めLOMだけを除去。epochs_pathとsha256に元の77,843時刻を固定。native/sourceは既存の同一実装を使用し、特別なkernel・selectorの変更はない。common.py、worker.py、coordinator.py、manifest.json、gate.json、optimized_*.txt、全shardに実行条件と証拠を保存。

coordinator.pyは1 worker、CPU0固定、8GiB RSS、900秒/進捗呼出し監視。計測済みshardは再開に使える。analyze.pyは再計算なしで統計・図を再生成する。元のイベントや統合版、solverは変更していない。
