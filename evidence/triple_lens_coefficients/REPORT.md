# Triple: レンズ配置に依存する係数の共有

境界多項式をレンズ配置だけの4つの基底と、源ごとのX,Y,rhoの組合せに分解した。既存の厳しい端点予算で使う80-bit係数だけ共有する。double版の共有と、短い通常ケースへの早期filter適用は全体速度が悪化したため除外した。[ALGORITHM.md](ALGORITHM.md)に式・所有権・精度・採否理由を保存。

Baselineは直前のtriple_point_sign/kernel.so。同じ入力、CPU0、数値worker1、atol=0、準備済みgeometry。support構築と積分は計時内、コンパイルは計時外。最終計測中のビルドなし。

|条件群|条件数|paired speedup中央値|最小|最大|
|---|---:|---:|---:|---:|
|nearby|36|1.0057x|0.9604x|1.1123x|
|contact|64|1.0077x|0.9780x|1.1274x|
|cold|36|0.9969x|0.9641x|1.0315x|

各条件の交互測定比。coldは新規PreparedRegularSupportの初回support構築を含む（オブジェクトの構築・破棄自体は両方式で計時外）。1付近の差は改善とは断定しない。一部grazingは従来探索も残り遅くなる。

## VBM 3方式との比較

同じ8個の異なる近傍座標を2巡、5方式の順序を回転・反転。各16回の中央値、ms。Uは一様、LDはlinear u=0.5。全方式同じrtol、atol=0。5回warmup後。

|case|profile|rtol|Algebraic|Singlepoly|Multipoly|Nopoly|
|---|---|---:|---:|---:|---:|---:|
|regular|U|0.001|0.1855|0.1551|0.2179|0.3720|
|regular|LD|0.001|0.2126|0.1738|0.2440|0.4156|
|regular|U|0.0001|0.2295|0.2682|0.3839|0.6514|
|regular|LD|0.0001|0.2545|0.2906|0.4138|0.7097|
|contact|U|0.001|1.1625|0.6580|0.8662|2.0003|
|contact|LD|0.001|1.5249|12.9188|17.2239|39.5001|
|contact|U|0.0001|1.0834|1.0152|1.3412|3.0993|
|contact|LD|0.0001|1.8946|52.0581|73.0215|172.5817|

## Support / flux内訳

|case|u|rtol|before support ms|after support ms|before flux ms|after flux ms|
|---|---:|---:|---:|---:|---:|---:|
|contact|0.0|0.0001|0.4050|0.4171|0.7883|0.7897|
|contact|0.5|0.0001|0.3906|0.3892|1.4690|1.3448|
|contact|0.0|0.001|0.3777|0.3855|0.6363|0.6462|
|contact|0.5|0.001|0.4147|0.4121|1.0947|0.9444|
|regular|0.0|0.0001|0.0749|0.0773|0.1200|0.1226|
|regular|0.5|0.0001|0.0767|0.0783|0.1404|0.1376|
|regular|0.0|0.001|0.0623|0.0633|0.0772|0.0803|
|regular|0.5|0.001|0.0807|0.0810|0.1092|0.1115|

supportはPreparedと後段探索の合算。段階中央値の和は厳密な時刻配賦ではない。今回はsupport探索・積分点・根の受理条件を変更せず、必要な係数表の再構築を削った。

## 検証と限界

Native 20/20、Debug radius/integrator/lens_coefficients 3/3 PASS。新しいlens_coefficients検査は8960個の係数包含をquad区間の独立構築と比較し、源・rho・配置・質量・半径の変化、identity拒否、lazy初期化、異なる源の同時利用を確認する。既存の46270符号・係数検査も維持。直接入力324検査、主比較Algebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、公開API36条件、2パラメータ規約の有限差分40チェックを実施。予算不足は証明成功にせずfail closed。value APIのparameter_derivative_evaluations=0を保持。

精度tierは従来通り。doubleの表は直接構築を保つ。既存のhardware 80-bit表は、同じ配置で4回以上成功したqueryの後、実際に64回の非空継続に達した場合だけ配置基底から組み合わせる。単発のcold計算は直接構築を保つ。quad積分・parameter derivative・flux結果cacheは追加しない。

高精度参照は同じalgebraic実装系列で、独立な物理的真値とは扱わない。VBMとの差だけでも正誤は決めない。従来からの対称LD点でのNopoly非有限16件をrawに保持し、fresh座標での比較と区別する。接触一様でSinglepoly並み、全体30%削減という目標の達否は上記の測定範囲で判断する。単独のscreen結果を全条件の改善とは扱わない。

verify-final.shで検証・計測を再実行できる。負の試作も保持。最終コードはfinal-source.tar.gz、変更はsource.patch、入力・バイナリ・結果のhashはprovenance.json / SHA256SUMS。既存dirty作業を保持し、commit/push/worktree作成はしていない。

## 採用しなかった試作

doubleの配置基底は8960係数テスト等で包含を確認できるが、統合した一様ケースでは遅くなったため使わない。早期filter開始も通常ケースで逆効果となり、64回の開始条件を維持した。microでの係数構築約33〜42倍は全体速度の倍率ではない。負のrawはscreen-integrated.log、paired-late.logと保存した試作source/binaryに残す。

## 累積比較

kernel-origin.soは角度最適化前のtriple_radial_projection_20261025/kernel.so。以下も同じ入力の交互測定。今回単体のbefore/afterと混同しない。

|条件群|条件数|累積speedup中央値|最小|最大|
|---|---:|---:|---:|---:|
|nearby|36|1.0069x|0.9687x|1.2238x|
|contact|64|1.0330x|0.9740x|1.5294x|

全条件30%削減は未達。通常ケースと単発coldの改善を示す結果ではない。Warmとcold、各profile/toleranceは分けて評価する。同条件のbefore/after比で改善を判断し、別の条件の絶対時間からLD追加費用などを推測しない。

## 代表接触の累積改善

|profile|rtol|before ms|after ms|paired speedup|
|---|---:|---:|---:|---:|
|U|0.001|1.1495|1.0773|1.0566x|
|U|0.0001|1.3272|1.2104|1.0978x|
|LD|0.001|1.5194|1.2738|1.2057x|
|LD|0.0001|2.0789|1.6230|1.2720x|

## 初期化コスト

activation.jsonはwarmup無しで新品backendの1〜12回目を追跡する。代表接触LDでは4回目に基底構築の追加約0.33〜0.35 msがあり、5回目以降のthroughputと区別する。4回目で終わる短い列では遅くなり得る。単発cold比較はその初期化を行わない。

|case|u|rtol|query|before ms|after ms|
|---|---:|---:|---:|---:|---:|
|contact|0.5|0.001|1|1.7628|1.8945|
|contact|0.5|0.001|4|1.4595|1.7878|
|contact|0.5|0.001|5|1.4661|1.3295|
|contact|0.5|0.001|12|1.1980|1.2002|
|contact|0.5|0.0001|1|2.1366|2.1866|
|contact|0.5|0.0001|4|1.7965|2.1428|
|contact|0.5|0.0001|5|1.7776|1.6415|
|contact|0.5|0.0001|12|1.8179|1.6998|
