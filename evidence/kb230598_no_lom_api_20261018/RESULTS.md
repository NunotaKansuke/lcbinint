# KB230598: LOMなし・一括公開APIの比較結果

**LDありではlcbinintとautodiff-vbmが中央値でほぼ同速。LDなしではautodiff-vbmが少し速い。**

同じ18観測系列・77,843点、同じ元チェーンの最良同時標本からLOMだけを外し、連星間隔を一定にした。年周視差は保持。再フィットやNUTSなし。各系列の全点を一回で公開APIへ渡し、外側の時刻ループ・chunking・paddingを使わない。軌跡計算も計時内。CPU0・float64、各条件7回の定常反復。

## 時間倍率

各系列の時間中央値からautodiff-vbmとの比を計算し、その18系列間の中央値を取った。**小さいほど速い。** 合計時間や点数で重み付けしていない。

| 実装 | LDなし | バンド別linear LDあり |
|---|---:|---:|
| autodiff-vbm | 1.00 | 1.00 |
| VBMicrolensing | 1.04 | 1.14 |
| lcbinint | 1.15 | 1.00 |
| MicroJAX | 7.19 | 7.06 |
| MicroLUX | 7.74 | 50.82 |

LC/ADのより正確な時間比はLDなし1.1543、LDあり1.00246。LDありの系列間IQRは0.7608–1.5610で、系列によって逆転する。0.2%の中央値差を有意な優劣と解釈しない。全実装のIQR・系列別時間・初回時間はREPORT.md、summary.json、timings.tsvと各shardに保存。

## 呼び出し方

- VBM: BinaryLightCurveParallax。
- autodiff-vbm: 同名public APIをJIT。
- lcbinint: binary_algebraic_boundary_batch_ffiへ系列全体と固定sを一括入力。
- MicroJAX: mag_binary(backend="cpu")へ系列全体と固定sを一括入力。
- MicroLUX: binary_mag_from_trajectoryへ系列全体と固定sを一括入力。

後3者は同じpublic parallax APIの軌跡出力をJIT内で共通利用する。未使用のAD増光率計算が除去されていることをoptimized HLOで確認した。LCのHLOは単一のLC batch FFIを含み、AD増光率のFFIを含まない。各実装内部の積分・schedulerのループは通常動作として残る。

model構築とhost/device入力準備、返却値の解析は計時外。出力同期は計時内。初回コンパイルは別記録、さらにwarmup1回後に7反復。LD有無の順序を交互にした。同じ固定パラメータでの再呼び出しと内部cacheを含む。パラメータが変わる推論・HMCの速度ではない。

前のLOMあり比較とは物理モデルも変わるため、前後の時間比をそのまま純粋なAPI overhead改善倍率と呼ばない。元イベントへのfitの良さを再検証する目的の実験でもない。

## 値の診断

全180条件・全点・全7反復が有限。反復値の相対幅は0。LCを分母とした最大相対差は以下。LCは独立な真値ではない。

| 比較先 | LDなし | LDあり |
|---|---:|---:|
| VBM | 0.0201% | 0.0528% |
| autodiff-vbm | 0.0201% | 0.4716% |
| MicroJAX | 0.00388% | 0.00355% |
| MicroLUX | 0.0171% | 0.7660% |

指定できるAPIではatol=rtol=1e-3。MicroJAX CPU公開APIは固定規則で要求tolを指定できない。MicroLUXのLDは固定10円環。この順位は指定設定でのAPI実行時間であり、独立に同じ精度を保証した速度順位ではない。LCの全域coverage認証も未実装のまま。今回は新たなsolver変更や認証緩和をしていない。

## 成果物と検証

180/180条件、18系列、LD有無、7反復の件数・配列shape・実観測時刻の完全一致・保存された時間中央値を確認。速度図の表示も確認済み。workerとcoordinatorは終了した。

- REPORT.md: IQRと詳細な計時境界
- summary.json / timings.tsv: 統計と各系列時間
- shards/: 全7反復の数値出力・生タイミング
- gate.json / optimized_*.txt: 少数点照合と余分なAD計算がないHLO証拠
- manifest.json / provenance_checks.json / hardware.json / completion.json
- SHA256SUMS

元イベント、統合版、solverや公開APIのproductionコードは変更せず、比較用スクリプトと成果物のみ追加した。
