# 接触時の全イベント探索: 分割方向の適応化

採用した変更は、保持済みBernstein係数から境界式 F と角度微分 F_t の方向別変化量を求め、箱の分割方向を選ぶこと。固定比4を全領域に使う代わりに、各式をそれぞれ正規化して両方の変化を考慮する。候補選択はdoubleの中点係数によるヒューリスティックで、除外・包含は従来の区間証明で行う。どの分割でも両方の子領域を残す。

誤差条件、区間演算、quadへの昇格条件、積分器、gradient専用処理は変更していない。Fluxのキャッシュは追加していない。極端な縦横比での方向制限と、非有限・退化した変化量での固定比fallbackを残す。

## Before / after

Baseline: ../triple_tolerance_cost_20261025/kernel.so を kernel-before.so として固定。同じ入力・CPU0・1 worker・atol=0。座標変換・コンパイルは計時外、support構築と積分は計時内。最後の計測時にコンパイルは行っていない。

|条件群|条件数|paired speedup中央値|最小|最大|
|---|---:|---:|---:|---:|
|近傍の異なる座標|36|1.0267x|0.9364x|1.2467x|
|接触・grazing|64|1.1152x|0.9842x|1.3198x|
|毎回新規PreparedRegularSupport|36|1.0346x|0.9707x|1.1772x|

比率は各条件内の交互測定から計算。1付近の差を確立した改善とは扱わない。Coldのオブジェクト構築・破棄は両方同じく計時外だが、初回seed/support構築は計時内。

## 探索の内訳

代表接触例の直接探索を100回ずつ計装。以下は1回あたりの件数。計装のclock時間は最終速度比較に使わない。

|処理|before|after|
|---|---:|---:|
|探索箱|611|513|
|局所physical証明|14|14|
|Bernstein係数の分割|386|309|
|係数の範囲制限|47|25|

splitにはrestrict内部の分割も含むため、両者の計時を足して費用を配賦しない。単なる箱の総数だけでなく、任意比で係数を作り直す回数が減った。物理式の局所証明がボトルネックだった、という結果ではない。

## VBM 3方式との比較

同じ8個の異なる近傍座標を2巡し、before/afterとVBM 3方式を回転・反転した順序で評価。各方式16回の中央値、単位ms。Uは一様、LDはlinear u=0.5。準備済みgeometry、5回warmup後。Algebraicのseed/support構築は計時内。

|case|profile|rtol|Algebraic|Singlepoly|Multipoly|Nopoly|
|---|---|---:|---:|---:|---:|---:|
|regular|U|0.001|0.1589|0.1301|0.1860|0.3230|
|regular|LD|0.001|0.1869|0.1630|0.2181|0.3870|
|regular|U|0.0001|0.2170|0.2681|0.3857|0.6613|
|regular|LD|0.0001|0.2449|0.2914|0.4158|0.7016|
|contact|U|0.001|1.3061|0.5061|0.6483|1.5029|
|contact|LD|0.001|1.6632|10.1056|13.9175|30.9371|
|contact|U|0.0001|1.5201|0.9806|1.2445|2.8856|
|contact|LD|0.0001|2.3273|46.1135|58.2032|143.6892|

## 準備と積分の段階別時間

|case|u|rtol|before support ms|after support ms|before flux ms|after flux ms|
|---|---:|---:|---:|---:|---:|---:|
|contact|0.0|0.0001|0.9203|0.7461|0.6070|0.5797|
|contact|0.5|0.0001|0.8901|0.7269|1.3218|1.3541|
|contact|0.0|0.001|1.0869|0.8532|0.5997|0.5983|
|contact|0.5|0.001|1.0552|0.8180|0.8695|0.8590|
|regular|0.0|0.0001|0.0635|0.0639|0.1076|0.1067|
|regular|0.5|0.0001|0.0791|0.0755|0.1414|0.1383|
|regular|0.0|0.001|0.0778|0.0799|0.0984|0.0990|
|regular|0.5|0.001|0.0731|0.0731|0.1028|0.1017|

supportはPreparedRegularSupportと、その内部または後段で行うglobal complement探索を合算して比較する。段階中央値の和は厳密な時刻配賦ではない。

## 検証

Native 17/17、Debugで選択したevents/integrator 2/2 PASS。直接入力324条件、主比較のAlgebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、2種類の公開パラメータ規約で有限差分40チェックがPASS。値だけのAPIはparameter_derivative_evaluations=0を保持。

新しい回帰テストは、接触前後でイベント数が10→12に変わる例を含む。イベント間の各区間について3点で独立の全角度根探索を行い、根数が変わらないことを調べる。主比較は要求rtolと、推定誤差+参照値の推定誤差の両方を確認した。

高精度参照は以前のalgebraic実装系列であり、独立な物理的真値とは位置づけない。VBM 3方式も併記し、数値差だけで一方が正しいとは判断しない。以前と同じ対称LD点のNopoly非有限値16件はrawから除外していない。

## 採用しなかった試作

* AVX2による係数分割: 約32万組の区間係数がbitwise一致したが、接触全体では約3.5%遅くなった。productionに含めない。
* 広い箱でのphysical包含証明とNewton候補によるgate: 追加証明費用に見合う分割削減が得られず、productionに含めない。
* 固定比の変更だけ: 速い例と遅い例が分かれるため採用しない。aspect*.jsonに保持。
* Krawczyk縮小領域の直接physical証明: 再構築を省ける回数が少なく、分割適応だけとの直接ablationで中央値約2%遅い。productionに含めない。

## 残る課題と再現

接触・一様でSinglepoly並みという目標は未達。今回の変更は現行二変数探索の無駄を減らすもので、binaryの一次元support計画に相当するアルゴリズムへ置き換えたわけではない。

verify-final.shをcheckout rootから実行する。native buildはbuild-native.logの構成を使用。kernel-build.sh / build-point.shは直接一点の計測器を作る。試作・負の結果を残し、最終結果は*-final.log、paired-stream.json、paired-contact-stream.json、cold-paired.json、stages.json。matched_vbm.pyは方式を順番に回す追加比較。source archiveとSHA256SUMSにコード・入力・バイナリ・結果の識別を保存した。既存dirty作業を保持し、commit/push/worktree作成はしていない。
