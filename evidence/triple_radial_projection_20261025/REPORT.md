# Triple: 半径28次resultantによる接触探索

二変数の全イベント探索を、半径二乗の28次support多項式で先に解く方式へ変更した。証明できなかった帯だけ既存探索へ渡す。数式・完全性・精度設計は[ALGORITHM.md](ALGORITHM.md)。D14経路は使わない。

Baselineは直前のtriple_event_search_20261025/kernel.so。同じ入力、CPU0、数値worker1、atol=0、準備済みgeometry。support構築と積分は計時内、コンパイルは計時外。最終計測中のビルドなし。

|条件群|条件数|paired speedup中央値|最小|最大|
|---|---:|---:|---:|---:|
|nearby|36|1.0552x|0.9509x|1.5284x|
|contact|64|1.1306x|0.8795x|1.5733x|
|cold|36|1.0060x|0.9804x|1.5053x|

各条件の交互測定比。coldは新規PreparedRegularSupportの初回support構築を含む（オブジェクトの構築・破棄自体は両方式で計時外）。1付近の差は改善とは断定しない。一部grazingは従来探索も残り遅くなる。

## VBM 3方式との比較

同じ8個の異なる近傍座標を2巡、5方式の順序を回転・反転。各16回の中央値、ms。Uは一様、LDはlinear u=0.5。全方式同じrtol、atol=0。5回warmup後。

|case|profile|rtol|Algebraic|Singlepoly|Multipoly|Nopoly|
|---|---|---:|---:|---:|---:|---:|
|regular|U|0.001|0.1982|0.1641|0.2307|0.3899|
|regular|LD|0.001|0.2030|0.1635|0.2322|0.3926|
|regular|U|0.0001|0.2351|0.2816|0.4015|0.6821|
|regular|LD|0.0001|0.2386|0.2784|0.3974|0.6795|
|contact|U|0.001|1.0624|0.5917|0.7356|1.7624|
|contact|LD|0.001|1.7255|12.6184|16.0053|37.7033|
|contact|U|0.0001|1.0853|0.9539|1.2226|2.8897|
|contact|LD|0.0001|2.3309|50.4678|69.1231|161.6003|

## Support / flux内訳

|case|u|rtol|before support ms|after support ms|before flux ms|after flux ms|
|---|---:|---:|---:|---:|---:|---:|
|contact|0.0|0.0001|0.9591|0.3760|0.7247|0.7516|
|contact|0.5|0.0001|0.9794|0.3996|1.7385|1.8081|
|contact|0.0|0.001|0.9920|0.4034|0.6617|0.6799|
|contact|0.5|0.001|1.0186|0.4016|0.9916|1.0857|
|regular|0.0|0.0001|0.0640|0.0683|0.1125|0.1094|
|regular|0.5|0.0001|0.0752|0.0735|0.1329|0.1234|
|regular|0.0|0.001|0.0570|0.0568|0.0747|0.0731|
|regular|0.5|0.001|0.0551|0.0556|0.0754|0.0790|

supportはPreparedと後段探索の合算。段階中央値の和は厳密な時刻配賦ではない。代表接触では12イベントを一次元側で証明でき、二変数探索箱は0。

## 検証と限界

Native 18/18、Debug events/integrator/resultant 3/3 PASS。厳密Gaussian rationalから生成したBernstein係数87個の包含、誤差半径演算16000端点チェックもPASS。直接入力324検査、主比較Algebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、公開API36条件、2パラメータ規約の有限差分40チェックを実施。予算不足は証明成功にせずfail closed。value APIのparameter_derivative_evaluations=0を保持。

係数構築だけhardware 80-bit（64-bit仮数）、根分離・積分はdouble。binary64係数構築では近接根の分離に失敗した比較をprecision.logに保存。新たな全面quadは追加していない。

高精度参照は同じalgebraic実装系列で、独立な物理的真値とは扱わない。VBMとの差だけでも正誤は決めない。従来からの対称LD点でのNopoly非有限16件をrawに保持し、fresh座標での比較と区別する。接触一様でSinglepoly並みという目標はまだ未達。

verify-final.shで検証・計測を再実行できる。負の試作も保持。最終コードはfinal-source.tar.gz、変更はsource.patch、入力・バイナリ・結果のhashはprovenance.json / SHA256SUMS。既存dirty作業を保持し、commit/push/worktree作成はしていない。
