# KB230598: 視差・Kepler軌道込みの増光率API比較

測定完了=True。18観測系列・77,843点、元のlegacyチェーンの最良同時標本を固定。再フィット・NUTS・座標系最適化なし。条件252/252、各7反復、CPU0・float64。

## 比較する範囲

全5実装の主表は、公式公開BinaryLightCurveKeplerが返した時刻別の光源位置と連星間隔を同じ入力にして、各実装の公開増光率APIを呼んだ時間。視差・Kepler軌道を無視した静的近似ではない。幾何の準備とhost/device入力作成は計時外。呼出し・chunking・出力同期は計時内。

通常のLightCurve全モデルAPIも比較するため、公式VBMとautodiff-vbmのBinaryLightCurveKeplerを別表で測定。こちらは軌道・視差計算を含む。lcbinintの通常LightCurveは現状この動的モデルに対応しないため、LC全モデルAPIを測ったかのように混ぜない。

公開API: VBM BinaryMag2、autodiff-vbm binary_mag_from_trajectory / binary_mag_limb_darkening_from_trajectory、MicroLUX binary_mag_from_trajectory（時刻別s対応）、MicroJAX mag_binary(backend="cpu")、lcbinint binary_algebraic_boundary_batch_ffi。後2者はsがscalar入力なのでJAX lax.mapで各時刻の公開APIを呼ぶ。特別な高速経路の追加・solver変更は行っていない。このscalar/batch境界の差もAPI実行時間に含まれる。

全実装で256点chunkへ揃え、端数は最終時刻を繰り返してpaddingし、出力を元の点数に戻した。padding分も実行時間に含む。初回時間を別記録し、1回warmup後にLDなし／ありを交互の順序で7回。定常時間は同じ入力に対する再呼び出しと内部cache再利用を含む。

LDなしと、バンド別の実イベントlinear LD（I=0.5281,V/MOA-V=0.70025,MOA-Red=0.614175）を比較。指定可能なAPIではatol=rtol=1e-3。MicroJAXの公開CPU APIは固定設定で同じ誤差の達成を保証しない。

## autodiff-vbmを1とした実行時間倍率

系列ごとの時間比を取ってから18系列の中央値とIQRを計算。1超は追加時間で、速度向上倍率ではない。

| 実装 | LDなし | バンド別LDあり |
|---|---:|---:|
| vbm_geometry | 1.13× [1.12, 1.14] | 1.33× [1.06, 1.52] |
| autodiff_vbm | 1× [1, 1] | 1× [1, 1] |
| lcbinint | 25.5× [24.4, 26.7] | 17.7× [14, 22.5] |
| microjax | 124× [117, 167] | 96.1× [88.2, 101] |
| microlux | 9.74× [8.95, 10.2] | 47.9× [38.5, 50.5] |

## 幾何固定・公開増光率APIの速度倍率

各系列で7回の時間中央値を取り、系列ごとの「相手 / lcbinint」の倍率を計算。その18系列間の中央値と四分位範囲を示す。1超ならlcbinintが速い。系列は同じイベントの重なる観測であり独立なイベント標本ではない。合計時間や観測点数で重み付けしない。

| 相手 | LDなし | バンド別LDあり |
|---|---:|---:|
| vbm_geometry | 0.044× [0.042, 0.0465] | 0.0778× [0.0471, 0.129] |
| autodiff_vbm | 0.0392× [0.0375, 0.041] | 0.0565× [0.0447, 0.0713] |
| microjax | 4.96× [4.73, 6.83] | 4.83× [4.59, 6.63] |
| microlux | 0.378× [0.323, 0.422] | 2.72× [2.35, 2.76] |

全5実装・両LDの全反復で有限だった共通系列数: 18/18。共通集合の集計はsummary.jsonに保存。有限であることは精度認証ではない。

## 軌道計算も含む公開LightCurveKepler API

| 統計 | LDなし | LDあり |
|---|---:|---:|
| VBM / autodiff-vbm の系列間中央値 [IQR] | 1.02× [1, 1.02] | 1.18× [0.961, 1.43] |

この表は1超ならautodiff-vbmが速い。上の5実装の表とは計測境界が異なる。

## LDの追加コスト

| 実装 | LDあり / LDなし の中央値 [IQR] |
|---|---:|
| vbm_geometry | 1.74× [1.01, 1.83] |
| autodiff_vbm | 1.39× [1.09, 1.66] |
| lcbinint | 1× [1, 1] |
| microjax | 0.974× [0.973, 0.978] |
| microlux | 6.85× [6.53, 7.38] |

## 値の診断（LCとの相対差。LCは真値ではない）

| 実装 | LDなし・有限点数／最大相対差 | LDあり・有限点数／最大相対差 |
|---|---:|---:|
| vbm_geometry | 77843/77843; 0.02916% | 77843/77843; 0.05514% |
| autodiff_vbm | 77843/77843; 0.02916% | 77843/77843; 0.6847% |
| lcbinint | 77843/77843; 0% | 77843/77843; 0% |
| microjax | 77843/77843; 0.003823% | 77843/77843; 0.003496% |
| microlux | 77843/77843; 0.01815% | 77843/77843; 0.7489% |
| vbm_full | 77843/77843; 0.02916% | 77843/77843; 0.05514% |
| autodiff_full | 77843/77843; 0.02916% | 77843/77843; 0.6847% |

NaNや許容誤差以上の不一致があれば、時間の順位を同精度・正しい出力の順位と解釈しない。LCの全域support認証は未実装で、有限出力や他実装との一致も独立認証ではない。MicroLUXのLDは固定10円環で、tolの指定だけではLD積分誤差が保証されない。warningや容量上限は各libraryのlogに残した。

## 来歴・再現

inputs.json、epochs.npz、geometry/*.npz、manifest.jsonにデータpath/hash、モデル、観測時刻、軌道幾何と計測境界を固定。外部ソース・nativeはexternal-provenance.jsonとprovenance_checks.jsonで確認。geometry gateは32点で全5実装の最大相対差0.009%未満、公式VBM対ADの座標差約1.4e-12以下。

worker.pyはdataset/profileごとのshardへ全7反復の数値出力と生タイミングを保存。coordinator.pyは1 worker、CPU0固定、8GiB RSSと900秒/進捗呼出しの監視。完了shardは再利用できる。分析だけの再生成はanalyze.py。元のイベント・統合版・solver実装には変更を加えていない。
