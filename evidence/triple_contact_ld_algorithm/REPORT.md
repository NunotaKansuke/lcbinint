# 接触・largeのLDと、一様接触のSinglepolyとの差

## 結果と測定範囲

要求rtol=1e-3/1e-4、atol=0の直接一点積分。9ケース×U/LD(u=.5)を変更前後で比較。以下は前回採用版(triple_root_ld_optimization)からの差。以前の報告の絶対msと今回のmsを引いて改善率を計算していない。

U/LDの倍率は同じ座標で4エンジン（U-before/U-after/LD-before/LD-after）を交互に回す専用測定を行った。centreは同一点、nearbyは中心から0.3rhoの8点を4巡。各32の対応比較、9回warmup、CPU0、数値workerは常に1つ。ビルドと本測定の重複なし。比は対応した呼び出しの比の中央値であり、時間の中央値同士の比とは異なる。

|case|rtol|入力|変更前LD/U|変更後LD/U|U時間短縮|LD時間短縮|
|---|---:|---|---:|---:|---:|---:|
|contact|1e-03|centre|1.145|1.161|4.8%|3.1%|
|contact|1e-03|nearby|1.208|1.205|3.0%|3.6%|
|contact|1e-04|centre|1.320|1.251|3.6%|9.1%|
|contact|1e-04|nearby|1.529|1.445|4.1%|8.8%|
|large|1e-03|centre|1.979|1.550|2.7%|21.5%|
|large|1e-03|nearby|1.427|1.349|1.3%|4.8%|
|large|1e-04|centre|3.963|2.887|4.5%|29.3%|
|large|1e-04|nearby|2.546|1.924|2.5%|18.5%|

接触のLD/Uは今回の対応測定では約1.2–1.5倍で、largeは特にrtol=1e-4で大きい。large中心点のLDは約3割短縮したが、依然としてUの約3倍残る。nearbyでも改善を確認しており、同一点の結果キャッシュによる速度値ではない。光度・積分結果のキャッシュは導入していない。

## 採用した実装

1. **接触のイベント位置を次のqueryの候補として保持。** 同じレンズidentity、同じrho、source移動<=.75rhoのときだけ前回の位置を候補として使う。各resultant root cellに近いものを最大2つ試し、失敗したら既存のdegree-five proposal solverへ進む。毎queryでresultantの全域完全性と現在の物理区間包含を再検証する。前回のproofやfluxを流用しない。レンズ変更で候補を無効化し、更新は接触経路のみに限定。中心のcontact反復ではdegree-five求根12回→0回を確認。
2. **難しいLDの内側誤差予算を調整。** loose valueかつresultant経由のLDだけ、局所relative budgetを要求rtolの.05倍から.4倍に変更。通常・strict・gradientは従来のまま。全体のrequested tolerance、weighted error estimate、difference safety、detail floor、global acceptance gateは維持。高い角度ceilingで予算を段階的に厳しくする機構と、既存sample/他の半径の再利用も維持。これは内側の過剰求積を減らす配分であり、最終rtolを緩める変更ではない。
3. **resultant前段の配列を実際の次数へ縮小。** QのR²次数は4以下、Bezout積は8以下なので複素Polyは29係数から9係数へ。実数determinantは従来の29係数。変換で参照するindexもweight+valuationの構造から8以下。120形状の3,480係数で、元実装と中心値・誤差半径が完全一致。単独で大きな一点速度改善は確認できていないため、主な速度改善の原因とは数えていない。

微分特有の処理はvalue-only経路へ追加していない。直接値とpublic値のparameter derivative evaluations=0を確認した。

## 一様接触のSinglepolyとの差の分解

contact / U / rtol=1e-3で、同じ8座標×8巡、5エンジンの順を回転・反転して測定。ここだけは加算できる**平均ms**を使う。algebraicのstage時計の追加は境界のsteady_clock呼び出しのみで、solver計算は同じ。

- support: 0.322945 ms
- fallback: 0.000048 ms
- flux: 0.468172 ms
- algebraic: 0.791165 ms
- Singlepoly: 0.534578 ms
- gap: 0.256587 ms
- flux_minus_Singlepoly: -0.066407 ms

平均gap = support + fallback + (flux - Singlepoly)という同じ比較枠での分解が成り立つ。今回、積分部分だけの費用はSinglepoly全体に近く、差の大半が完全性証明を含む準備に残った。イベント候補の再利用だけでこの固定費全体が消えたとは言えない。一様接触1e-3でSinglepolyとの差を解消したという結果ではない。

## 不採用の試行

- 角度level4から修復へ入る案: contact/large LDの時間が増えたため不採用。`rejected-early-repair/`。
- arcごとに独立した求積次数を持つ案: 複雑さに見合う改善なし。`arc-trial/`。
- 実・複素係数convolutionの誤差をまとめる案: 全体速度の改善を確認できず、接触で悪化した版もあった。丸め誤差の扱いは元に戻した。`real-block-budget/`, `rejected-full-block/`。
- 中央のoccupancy witnessから一様の自動endpoint予算を使う案: 一様接触の明確な改善なし。`witness-budget02/`。
- support係数をbinary64だけで作る案: previewで物理fallbackのbox数がcontact 442、large 546まで増え、遅くなった。元のhardware long-double係数を保持。`rejected-double-coefficients/`, `double-coefficient-preview.json`。

## 全36条件のbefore/after

32対応ペア、9回warmup。同じnearby8座標を4巡。速度比=median(before/after)。数%の差には測定揺らぎがある。通常系の追試はrepeat-normal.json（128対応ペア）に別保存し、初回を消していない。

|case|profile|rtol|before ms|after ms|paired speedup|
|---|---|---:|---:|---:|---:|
|asymmetric|U|1e-04|1.0922|1.0863|1.0184x|
|asymmetric|LD|1e-04|1.2725|1.1739|1.0757x|
|asymmetric|U|1e-03|1.0144|1.0145|1.0112x|
|asymmetric|LD|1e-03|1.1156|1.0833|1.0259x|
|collinear|U|1e-04|0.8649|0.8631|1.0112x|
|collinear|LD|1e-04|1.1836|1.1151|1.0909x|
|collinear|U|1e-03|0.7914|0.7474|1.0258x|
|collinear|LD|1e-03|0.9557|0.9240|1.0291x|
|contact|U|1e-04|0.7712|0.7644|1.0236x|
|contact|LD|1e-04|1.2405|1.1486|1.1038x|
|contact|U|1e-03|0.7116|0.6935|1.0441x|
|contact|LD|1e-03|0.8676|0.8346|1.0507x|
|contact_rotated|U|1e-04|0.8031|0.7777|1.0288x|
|contact_rotated|LD|1e-04|1.2210|1.1183|1.1064x|
|contact_rotated|U|1e-03|0.7448|0.7281|1.0369x|
|contact_rotated|LD|1e-03|0.9081|0.8796|1.0474x|
|far|U|1e-04|0.0683|0.0638|1.0563x|
|far|LD|1e-04|0.0588|0.0601|0.9925x|
|far|U|1e-03|0.0370|0.0369|1.0018x|
|far|LD|1e-03|0.0457|0.0437|1.0926x|
|large|U|1e-04|1.0135|0.9895|1.0273x|
|large|LD|1e-04|2.3046|1.9275|1.1984x|
|large|U|1e-03|0.8295|0.8274|1.0129x|
|large|LD|1e-03|1.2054|1.0985|1.0463x|
|planet|U|1e-04|0.0990|0.0996|1.0014x|
|planet|LD|1e-04|0.1201|0.1207|0.9970x|
|planet|U|1e-03|0.0627|0.0642|0.9788x|
|planet|LD|1e-03|0.0669|0.0664|1.0073x|
|regular|U|1e-04|0.0944|0.0956|0.9955x|
|regular|LD|1e-04|0.1076|0.1104|0.9898x|
|regular|U|1e-03|0.0804|0.0801|1.0019x|
|regular|LD|1e-03|0.0794|0.0804|0.9968x|
|symmetric|U|1e-04|0.1311|0.1285|1.0120x|
|symmetric|LD|1e-04|0.1634|0.1653|1.0002x|
|symmetric|U|1e-03|0.1085|0.1050|1.0128x|
|symmetric|LD|1e-03|0.1101|0.1119|1.0028x|

## VBM Singlepoly / Multipoly / Nopoly（全36条件）

同じnearby8点×2巡、5回warmup、5エンジンの順を回転・反転。Tol=0、RelTol=要求値、MultiMag(U)/MultiMagDark(LD)、a1=uを設定。geometryは永続。時間はms中央値。セルの括弧は非有限数/要求誤差超過数。各methodのannuliはcomparison.csvとrawに保存。VBM一致を正解認定には使っていない。

|case|profile|rtol|algebraic|Singlepoly|Multipoly|Nopoly|
|---|---|---:|---:|---:|---:|---:|
|asymmetric|U|1e-04|1.0774 (0/0)|0.3786 (0/0)|0.5266 (0/0)|1.2224 (0/0)|
|asymmetric|LD|1e-04|1.4254 (0/0)|9.7072 (0/0)|13.9961 (0/0)|33.3641 (0/0)|
|asymmetric|U|1e-03|1.2568 (0/0)|0.2663 (0/0)|0.3586 (0/0)|0.7963 (0/0)|
|asymmetric|LD|1e-03|1.2514 (0/0)|2.3987 (0/0)|3.2537 (0/0)|7.4609 (0/0)|
|collinear|U|1e-04|0.9043 (0/0)|0.7082 (0/0)|0.9543 (0/0)|2.2568 (0/0)|
|collinear|LD|1e-04|1.1905 (0/0)|21.8198 (0/0)|28.0030 (0/0)|72.9965 (0/0)|
|collinear|U|1e-03|0.8640 (0/0)|0.3576 (0/0)|0.4631 (0/0)|1.0885 (0/0)|
|collinear|LD|1e-03|1.1077 (0/0)|5.0167 (0/0)|6.1375 (0/0)|15.2975 (0/0)|
|contact|U|1e-04|0.8748 (0/0)|0.9740 (0/0)|1.2357 (0/0)|2.9699 (0/0)|
|contact|LD|1e-04|1.4930 (0/0)|51.9206 (0/0)|66.3012 (0/0)|167.8547 (0/0)|
|contact|U|1e-03|0.8360 (0/0)|0.5202 (0/0)|0.6648 (0/0)|1.5308 (0/0)|
|contact|LD|1e-03|0.9808 (0/0)|10.6026 (0/0)|14.1651 (0/0)|32.5199 (0/0)|
|contact_rotated|U|1e-04|0.8533 (0/0)|0.9103 (0/0)|1.2131 (0/0)|3.0040 (0/0)|
|contact_rotated|LD|1e-04|1.2744 (0/0)|46.5501 (0/0)|62.4290 (0/0)|156.2057 (0/0)|
|contact_rotated|U|1e-03|0.7919 (0/0)|0.4610 (0/0)|0.6138 (0/0)|1.4964 (0/0)|
|contact_rotated|LD|1e-03|0.9749 (0/0)|10.6555 (0/0)|13.9354 (0/0)|33.5730 (0/0)|
|far|U|1e-04|0.0720 (0/0)|0.1877 (0/0)|0.2405 (0/0)|0.3472 (0/0)|
|far|LD|1e-04|0.0840 (0/0)|0.2271 (0/0)|0.3099 (0/0)|0.3923 (0/0)|
|far|U|1e-03|0.0518 (0/0)|0.1152 (0/0)|0.1497 (0/0)|0.2154 (0/0)|
|far|LD|1e-03|0.0578 (0/0)|0.1340 (0/0)|0.1738 (0/0)|0.2415 (0/0)|
|large|U|1e-04|1.2981 (0/0)|0.9237 (0/0)|1.2614 (0/0)|2.9965 (0/0)|
|large|LD|1e-04|2.4271 (0/0)|53.6210 (0/0)|72.5225 (0/0)|167.2224 (0/0)|
|large|U|1e-03|0.8812 (0/0)|0.4458 (0/0)|0.5741 (0/0)|1.3344 (0/0)|
|large|LD|1e-03|1.2380 (0/0)|10.8556 (0/0)|14.2426 (0/0)|33.8914 (0/0)|
|planet|U|1e-04|0.1176 (0/0)|0.2891 (0/0)|0.3754 (0/0)|0.8618 (0/0)|
|planet|LD|1e-04|0.1245 (0/0)|0.4478 (0/0)|0.5720 (0/0)|1.3329 (0/0)|
|planet|U|1e-03|0.0779 (0/0)|0.1561 (0/0)|0.2073 (0/0)|0.4545 (0/0)|
|planet|LD|1e-03|0.0827 (0/0)|0.1637 (0/0)|0.2137 (0/0)|0.4774 (0/0)|
|regular|U|1e-04|0.1159 (0/0)|0.1979 (0/0)|0.2877 (0/0)|0.4797 (0/0)|
|regular|LD|1e-04|0.1232 (0/0)|0.2123 (0/0)|0.2923 (0/0)|0.4865 (0/0)|
|regular|U|1e-03|0.0927 (0/0)|0.1136 (0/0)|0.1587 (0/0)|0.2701 (0/0)|
|regular|LD|1e-03|0.1082 (0/0)|0.1286 (0/0)|0.1831 (0/0)|0.3081 (0/0)|
|symmetric|U|1e-04|0.1509 (0/0)|0.2610 (0/0)|0.6256 (0/0)|0.4596 (0/0)|
|symmetric|LD|1e-04|0.1949 (0/0)|1.6446 (0/0)|4.1169 (0/0)|2.7573 (0/0)|
|symmetric|U|1e-03|0.1731 (0/0)|0.1888 (0/0)|0.4589 (0/0)|0.3320 (0/0)|
|symmetric|LD|1e-03|0.1339 (0/0)|0.4006 (0/0)|0.9963 (0/0)|0.7079 (0/0)|

## 全64接触/grazing固定点

5回warmup後32対応ペア。失敗・遅くなった条件も保持。

|case|profile|rtol|before ms|after ms|paired speedup|
|---|---|---:|---:|---:|---:|
|contact|U|1e-03|0.7319|0.7073|1.0468x|
|contact|U|1e-04|0.7979|0.7677|1.0554x|
|contact|LD|1e-03|0.8384|0.8050|1.0421x|
|contact|LD|1e-04|1.0433|0.9586|1.0848x|
|large|U|1e-03|0.9379|0.8920|1.0444x|
|large|U|1e-04|1.4682|1.4268|1.0357x|
|large|LD|1e-03|1.8117|1.3889|1.2801x|
|large|LD|1e-04|6.0851|4.2904|1.4169x|
|contact_rotated|U|1e-03|0.7356|0.7099|1.0339x|
|contact_rotated|U|1e-04|0.7937|0.7628|1.0576x|
|contact_rotated|LD|1e-03|1.1694|1.0303|1.0451x|
|contact_rotated|LD|1e-04|1.0895|0.9659|1.0882x|
|collinear|U|1e-03|0.7694|0.7670|1.0267x|
|collinear|U|1e-04|0.7831|0.7646|1.0010x|
|collinear|LD|1e-03|0.8984|0.8682|1.0656x|
|collinear|LD|1e-04|1.0943|1.0098|1.1118x|
|grazing0|U|1e-03|1.2639|1.2836|0.9906x|
|grazing0|U|1e-04|2.7476|2.7257|1.0135x|
|grazing0|LD|1e-03|1.2234|1.2012|1.0322x|
|grazing0|LD|1e-04|5.9686|5.2873|1.1294x|
|grazing1|U|1e-03|1.3328|1.3217|0.9921x|
|grazing1|U|1e-04|1.4422|1.4312|1.0235x|
|grazing1|LD|1e-03|1.3505|1.3425|1.0109x|
|grazing1|LD|1e-04|1.4734|1.4420|1.0136x|
|grazing2|U|1e-03|1.5703|1.5720|0.9977x|
|grazing2|U|1e-04|1.6582|1.7407|0.9821x|
|grazing2|LD|1e-03|1.8224|1.7957|1.0205x|
|grazing2|LD|1e-04|1.8679|1.7911|1.0300x|
|grazing3|U|1e-03|1.8229|1.8074|1.0061x|
|grazing3|U|1e-04|1.8945|1.8754|1.0172x|
|grazing3|LD|1e-03|2.0455|2.0914|0.9981x|
|grazing3|LD|1e-04|2.8006|2.5368|1.0999x|
|grazing4|U|1e-03|1.2037|1.1867|1.0130x|
|grazing4|U|1e-04|1.3909|1.3731|1.0087x|
|grazing4|LD|1e-03|1.3440|1.3437|1.0100x|
|grazing4|LD|1e-04|1.8282|1.7435|1.0593x|
|grazing5|U|1e-03|1.4961|1.4769|1.0186x|
|grazing5|U|1e-04|1.5837|1.5782|1.0146x|
|grazing5|LD|1e-03|1.7132|1.6577|1.0237x|
|grazing5|LD|1e-04|2.1216|1.9954|1.0729x|
|grazing6|U|1e-03|1.7056|1.6586|1.0373x|
|grazing6|U|1e-04|1.7834|1.7658|1.0211x|
|grazing6|LD|1e-03|1.7891|1.7948|1.0207x|
|grazing6|LD|1e-04|2.0459|1.9443|1.0451x|
|grazing7|U|1e-03|2.0212|2.0141|0.9995x|
|grazing7|U|1e-04|2.1908|2.2228|0.9966x|
|grazing7|LD|1e-03|2.3494|2.3412|0.9995x|
|grazing7|LD|1e-04|2.5573|2.5211|1.0113x|
|grazing8|U|1e-03|1.4069|1.4071|1.0117x|
|grazing8|U|1e-04|2.4364|2.4943|0.9983x|
|grazing8|LD|1e-03|1.5860|1.5913|1.0060x|
|grazing8|LD|1e-04|5.6518|5.3509|1.0575x|
|grazing9|U|1e-03|1.1927|1.1564|1.0233x|
|grazing9|U|1e-04|1.4325|1.3182|1.0225x|
|grazing9|LD|1e-03|1.7542|1.7671|1.0452x|
|grazing9|LD|1e-04|1.9796|1.8812|1.0574x|
|grazing10|U|1e-03|1.5981|1.6258|0.9973x|
|grazing10|U|1e-04|1.4959|1.4881|1.0168x|
|grazing10|LD|1e-03|1.7107|1.6945|1.0169x|
|grazing10|LD|1e-04|1.8840|1.7549|1.0667x|
|grazing11|U|1e-03|2.1506|2.1324|1.0033x|
|grazing11|U|1e-04|2.1099|2.0754|1.0145x|
|grazing11|LD|1e-03|3.0715|2.9568|1.0074x|
|grazing11|LD|1e-04|2.9202|2.8699|0.9921x|

## 検証・保存物

{
  "status": "PASS",
  "native_tests": 21,
  "debug_tests": 2,
  "coefficient_centre_and_radius_parity": 3480,
  "direct_point_conditions": 324,
  "nearby_conditions": 36,
  "contact_grazing_conditions": 64,
  "cold_conditions": 36,
  "heldout": 120,
  "ld_extremes": 64,
  "public_values": 36,
  "gradient_finite_difference_comparisons": 40,
  "max_requested_error_fraction": 0.4337119211073848,
  "vbm_nonfinite": {
    "Singlepoly": 0,
    "Multipoly": 0,
    "Nopoly": 0
  },
  "vbm_above_requested": {
    "Singlepoly": 0,
    "Multipoly": 0,
    "Nopoly": 0
  }
}

保存済みtight referenceに対して、要求相対誤差とreported+reference errorの両条件を確認。LD極端値はu=0,1を16のcontact/large/collinear/rotated/grazing入力で確認し、u=1参照は正規化前fluxの厳密な線形性からtight U/u=.5参照と誤差を合成した。独立手法による全面的な正しさの認定ではない。

- `paired-profiles.json`: U/LDを同じ入力で対応させた全呼び出し。
- `gap-stages.json`, `gap-summary.json`: Singlepolyとの差の加算可能な分解。
- `audit.json`, `saved-heldout.json`, `ld-extremes.json`, `public-values.json`: 値・誤差・仕事量。
- `paired-stream.json`, `paired-contact-stream.json`, `cold-paired.json`: 全before/after生データ。coldは毎回新しいPreparedRegularSupport、constructor/destructorはタイマー外、初回seed/証明/係数構築は中。
- `stages.json`: 別の16対応ペアでの大区分。各区間の中央値の和は全体中央値と一致しない。
- `gradient-*.json`: 10パラメータ×2刻み×2パラメータ規約の差分比較。
- `source.patch`: 今回の5ファイルだけの差分。`final-source.tar.gz`, `provenance.json`, `SHA256SUMS`: source・バイナリ・入力の同定。

通常のU/LD、strict、gradientの最適化済み経路を保ち、接触だけを対象とした変更に絞った。既存のdirty checkoutを保持。commit/push、新しいworktreeは作成していない。
