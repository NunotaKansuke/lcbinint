# 比較結果の要点

12ケース × 5ライブラリ、LDなし／linear LD=0.5、値／値＋7微分を公開APIで再測定した。VBMicrolensingは値のみ。216条件それぞれ7回、計1512回の定常呼び出しが完了した。close_planetとequal_massを追加し、同じ幾何・時刻列をLD有無で対にした。

各ケースの時間中央値から倍率を計算し、その倍率のケース間中央値と四分位範囲を使った。合計時間による順位付けはしない。下表は全ライブラリ・両LDで値と微分が有限、lcbinintのgradient_validも有効だった共通11ケース。stratified_00は主表から除外し、全12ケースの表もREPORT.mdに残した。

倍率は相手の時間 / lcbinintの時間。1超ならlcbinintが速い。

| 相手 | 値・LDなし | 値・LDあり | 値＋7微分・LDなし | 値＋7微分・LDあり |
|---|---:|---:|---:|---:|
| VBMicrolensing | 0.75× | 1.99× | — | — |
| MicroLUX | 4.75× | 20.29× | 11.70× | 68.37× |
| MicroJAX | 9.40× | 9.31× | 16.51× | 17.15× |
| autodiff-vbm | 0.68× | 1.20× | 0.64× | 1.15× |

LDなしではVBMとautodiff-vbmの方が中央値で速い。LDありでは中央値でlcbinintが上回るが、autodiff-vbmとの倍率の四分位範囲は1をまたぎ、ケース依存がある。lcbinintが全ケースで最速という結果ではない。

lcbinintの微分追加コストはLDなし1.56倍、LDあり1.68倍。LD追加コストは値1.01倍、値＋微分1.07倍。小光源の対照群では多くのライブラリがLDをほぼ無費用で処理する一方、難所群では差が広がる。群別統計、四分位範囲、ケース別倍率、初回時間はREPORT.md・summary.json・case_ratios.tsvに保存した。

## 数値的な限界

- 共通11ケースは有限出力の候補集合であり、独立な精度認証ではない。MicroJAX CPU APIはtolを指定できず、他は要求atol=rtol=1e-3だが同じ達成誤差を保証しない。
- stratified_00ではMicroJAXの値が両LDとも25/27点で有限。lcbinintの微分は両LDとも182/189成分がvalidで、このケースを主表から全ライブラリ共通で除外した。
- lcbinintのgradient-mode statusはLDなしOK=2148, support_unproven=1169、LDありOK=2156, support_unproven=1161（各3317点）。有限微分は各23219成分、validは各23212成分。値の収束・有限性をsupport認証と同一視しない。
- case117でVBMicrolensingとlcbinintの値の最大相対差 |VBM-LC|/|LC| はLDなし43.52%、LDあり27.65%。独立な真値は今回決定しておらず、どちらの不具合とも断定しない。ここでの速度はAPI実行時間であり、同精度を達成する時間ではない。
- 値の7回反復の最大相対幅は4.19e-16未満。これは反復の安定性を示すだけで、精度認証ではない。
- 同じ入力の再呼び出しとAPI内部cache再利用を含む定常時間。モデル生成・初回JITは主倍率から分離した。12 workloadは独立な無作為標本ではない。

## 検証・来歴

入力の対一致、全60組・216条件・各7サンプル、配列shape、倍率集計、ソースとnative hash不変を検証した。2枚の図を描画し表示を確認した。コーディネータとworkerは終了し、残存プロセスなし。整理済みsolverと外部ライブラリは今回の測定のために変更していない。先行の計測補助処理を修正した経緯はMETHOD_CHANGE.mdに記録し、旧試行の時間は混ぜていない。

- REPORT.md: 四分位範囲を含む詳細表
- speed_ratios.png / .pdf: LD別の速度倍率、点=ケース間中央値、棒=四分位範囲
- paired_cost_ratios.png / .pdf: 微分とLDの追加コスト
- shards/*/*/raw.npz, result.json: 全数値出力と生の計測時間
- validation.json, manifest.json, external-provenance.json: 検証と固定した実装来歴
- SHA256SUMS: 最終成果物と全shardのチェックサム
