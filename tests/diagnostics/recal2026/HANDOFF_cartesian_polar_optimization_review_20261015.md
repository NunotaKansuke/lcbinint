# Cartesian / Polar 全体最適化の再調査

checkout: `/rogue1_8/nunota/lcbinint`、branch: `feature/boundary-error-and-discriminant-support`、基準HEAD: `ee4d1c4e`。

## 結論

最初に試す価値があるのは **Cartesian初期16→8、Polar初期半径4→2**。誤差係数を緩めずに探索量を減らせる。16形状の小規模比較では両者に改善があり、特にPolar LDは約1.83–1.87倍だった。ただし既知の予算切れ4形状を含む選別コーパスであり、全体の改善率や精度保証には使わない。

次はPolar角度誤差の初期推定、LD半径誤差予算、求根中の写像と微分の算術共有。Cartesianには過小推定も残るため、許容値や安全係数を全体に緩めてはいけない。flood fill、境界補正、実際のレンズ写像を維持する。

## 保存データ全体で確認したこと

seed込み比較の7,216形状×2目標×2手法を集計し、別途内部完成監査済みのPolar14,432条件を照合した。参照は保存VBM RelTol1e-6と独立に裁定済みの3参照。数学的な全域保証とは扱わない。

以下の「実誤差・実精度・偽受理」はこの参照との照合を表す。参照自身にも精度限界があり、特に1e-6付近の小さな差を真の積分誤差と同一視しない。

| Polar | 目標 | 実誤差 / 目標の中央値 | 推定誤差 / 実誤差の中央値 | 滑らかな角度誤差 / 総推定誤差の中央値 | 半径誤差 / 総推定誤差の中央値 |
|---|---:|---:|---:|---:|---:|
| Uniform | 1e-3 | 0.004595 | 168.4 | 70.4% | 0.2% |
| Uniform | 1e-4 | 0.004330 | 191.0 | 75.7% | 0.2% |
| LD | 1e-3 | 0.005275 | 143.0 | 67.3% | 1.4% |
| LD | 1e-4 | 0.011420 | 70.37 | 74.1% | 0.8% |

これらは誤差の内訳でありCPU時間の内訳ではない。Polar完成監査の全条件で裁定後の偽受理0。探索が使う写像評価数の比率の中央値はUniform30–35%、LD20–24%。この比率も時間比率とは異なる。

Cartesianの同じ保存比較には、偽受理がUniform81/155、LD54/118（1e-3/1e-4）ある。初期16を「完成済み精度保証」と扱わない。1e-3で追加分割0はUniform2527/3456、LD2532/3448。要求を1e-4にしても評価数が同じなのはそれぞれ2183/3456、2196/3448。初期走査だけで停止するケースが多く、初期格子を減らす余地がある。

現在のseed構築は中央値約5.7–5.9us、個別に測ったseed時間 / cold呼び出し時間の中央値は約1.1–1.4%。seedキャッシュあり/なしの速度差は中央値約1–2%。別計測なので厳密な加算的な費用分解ではないが、ここを主目標にして大幅改善を期待する根拠は乏しい。古いseed最適化前の約5% aggregate phase表は現状へ流用しない。

## 小規模の初期格子比較

CPU0、1 thread、cold3回中央値。中心像とcausticは事前構築し、seedキャッシュmissと適応積分を計時。16形状で設定の実行順を交互にした。4回帰例＋4既知予算切れ＋8固定seedの抽出入力。

| 手法 | 光源 | 目標 | 両設定で受理・実精度達成した組 | 従来 / 粗い初期格子の中央値 |
|---|---|---:|---:|---:|
| Cartesian16→8 | Uniform | 1e-3 | 4 | 1.536 |
| Cartesian16→8 | Uniform | 1e-4 | 4 | 1.626 |
| Cartesian16→8 | LD | 1e-3 | 4 | 1.553 |
| Cartesian16→8 | LD | 1e-4 | 4 | 1.512 |
| Polar4→2 | Uniform | 1e-3 | 9 | 1.176 |
| Polar4→2 | Uniform | 1e-4 | 9 | 1.100 |
| Polar4→2 | LD | 1e-3 | 7 | 1.871 |
| Polar4→2 | LD | 1e-4 | 7 | 1.833 |

新しく実精度を失った条件0。Cartesian初期16の例外4形状は初期8で消えたが、既存のUniform誤受理4906/7196は一部残る。これらと未受理条件はsummary.jsonに保持し、速度の表だけでは完成を判断しない。Polarの例外・誤受理は両初期格子とも0。この小規模結果だけでデフォルトを変更していない。

## 計測コードを修正したこと

1. `AdaptivePolarRequest::error_indicator` は既にmagnification誤差。旧runnerがさらにsource_fluxで割っていたため、二重正規化を除去。Cartesianは生フラックス誤差なので従来の正規化を維持。
2. 旧runnerはCartesian例外で後続Polarも失敗扱いにした。手法・目標ごとのcatchへ変更し、失敗行を23列で出す。旧比較で欠測にした624 Polar条件には全て別の完成監査の計算結果があり、偽受理0。**欠測のPolar時間を別監査から埋めて速度比較することはしていない。**
3. campaign再開前にrunner・source/header・library・入力・抽出IDの同一性を確認。異なる実装で旧shardを再利用してmanifestだけ更新する事故を拒否。別実装には`--output`で新しい保存先を指定する。
4. runnerに明示的なCartesian8/16・Polar2/4の診断引数を追加。

小規模比較の384 timing rowsで23列・重複なしを確認。baseline Polar32条件を完成監査APIと比較し、増光率差は相対1e-7未満。推定誤差は実際の許容予算と整合。推定器の数値そのものは別経路で丸め差に敏感なのでbit一致を要件にしない。旧manifest/executable/rawのハッシュが再開拒否前後で不変なことも確認した。

## 次の実装候補と必要な検証

1. **初期格子。** Polar2を保存コーパス全体と独立参照行列で検証。Cartesian8の既知誤受理を切り分けつつ、薄い像・gap・junction・粗い初期探索の証人・予算の契約を維持。高倍率/低倍率を分け、初期格子変更がどの部分を減らすか記録する。
2. **Polarの初期角度誤差。** `adaptive_polar_impl.inc:make_panel`は補正Boole値に64倍の低次Simpson defectを課す。smoothの収縮後だけ高次比較へ切り替えるため初期段階が重い。初期から返す積分と同次数の推定を作る候補。ただし共有9点だけの一致では失敗例4906/7196があり、独立Gauss点と探索・中心像の実測証人は残す。独立点を増やした費用も必ず測る。
3. **LD半径誤差の配分。** 半径求積の局所予算はabsolute density2%またはrelative column8%、さらに8倍の指標。最終半径項がLDでも1%前後しかないため、列の角度重みを使って全体予算から配分し直す候補。単に係数を下げるのではなく、境界位置の不確かさと非入れ子の実測チェックを残す。
4. **写像と微分の算術共有。** Polar `radial_state`は写像で2レンズの分母を計算した後、Jacobianで同じ分母を再計算。レンズごとの逆分母を共有する候補。LD自体は既に解析sqrtを使用。単純なlookup化より写像計算・求根・重みへの共有を優先する。
5. **LD表の初期化。** Cartesianのlinear LD本体は解析sqrtだが、入口で20001点の明るさ表を構築し、端の明るさだけ参照する部分がある。linear経路の端値を解析式にすれば初回費用を削れる可能性。今回のseed込みタイマーはLD表を事前構築しているので、図の速度にはこの費用が入らない。実運用の初回と再利用呼び出しを別に測る必要がある。
6. **誤差計算の算術・記憶処理。** retained角度列を走査するquartic/degree8補間、Gauss点の同じ補間重み再計算、2種類の列index、priority queueのpanelコピーとcontact pieces確保。固定位置の補間重みを共有する案は求積・証人を減らさずに試せる。費用はまだ直接計測していないので推測段階。

source-limbの6次多項式を厳密な分母で割るLD評価も代数的には可能だが、小さいrhoではHornerの相殺が重大。単なる多項式置換は採用候補にせず、丸め誤差の評価と直接写像への復帰を作ってから検討する。画像全体の楕円近似やモデルフラックスの差し引きは使用しない。

## 成果物と再現

主集計: `tests/diagnostics/results/recal2026/cartesian-polar-optimization-review-20261015/{REPORT.md,summary.json,matched_conditions.tsv,polar_audit_conditions.tsv}`。

小規模実測: 同ディレクトリの `grid-pilot/{REPORT.md,summary.json,runner,*-input.tsv,*-baseline.tsv,*-coarse.tsv}`。再開拒否確認: `resume-guard-check.json`。

集計コード: `tests/diagnostics/recal2026/cartesian_polar_optimization_review_20261015.py`。

実測コード: `tests/diagnostics/recal2026/cartesian_polar_grid_pilot_20261015.py`。既存結果の上書きを避けるため同じ保存先の再実行を拒否する。再計測時は新しいOUTPUT/OUTを使う。

このターンの変更は診断runner・campaign driver・新しい集計/実測スクリプトとこの資料。productionの積分ポリシーは変更していない。並行作業のステージ済み変更とその他のdirtyファイルを保持。追加のcommit/push、masterへのmergeは未実施。
