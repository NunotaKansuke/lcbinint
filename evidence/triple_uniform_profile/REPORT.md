# Triple: プロファイルに基づく通常ケースの最適化

通常の複素数長を安全な範囲ではsqrt(norm)で計算し、極端な値は既存hypotへ戻す。double区間のイベント証明には既存の解析的Ray微分式を使い、汎用Jetの積の連鎖を減らした。許容誤差・安全率・受理条件は変更していない。[ALGORITHM.md](ALGORITHM.md)。

Baselineは直前のtriple_lens_coefficients/kernel.so。同じ入力、CPU0、数値worker1、atol=0、準備済みgeometry。support構築と積分は計時内、コンパイルは計時外。最終計測中のビルドなし。

|条件群|条件数|paired speedup中央値|最小|最大|
|---|---:|---:|---:|---:|
|nearby|36|1.0572x|1.0039x|1.4422x|
|contact|64|1.0305x|1.0018x|1.0893x|
|cold|36|1.1528x|1.0081x|1.4354x|

各条件の交互測定比。coldは新規PreparedRegularSupportの初回support構築を含む（オブジェクトの構築・破棄自体は両方式で計時外）。1付近の差は改善とは断定しない。一部grazingは従来探索も残り遅くなる。

## VBM 3方式との比較

同じ8個の異なる近傍座標を2巡、5方式の順序を回転・反転。各16回の中央値、ms。Uは一様、LDはlinear u=0.5。全方式同じrtol、atol=0。5回warmup後。

|case|profile|rtol|Algebraic|Singlepoly|Multipoly|Nopoly|
|---|---|---:|---:|---:|---:|---:|
|regular|U|0.001|0.1425|0.1662|0.2351|0.4009|
|regular|LD|0.001|0.1206|0.1498|0.2189|0.3661|
|regular|U|0.0001|0.1420|0.2302|0.3483|0.5474|
|regular|LD|0.0001|0.1719|0.2677|0.3807|0.6416|
|contact|U|0.001|1.0226|0.6352|0.7873|1.8980|
|contact|LD|0.001|1.3588|12.8867|16.8715|38.1651|
|contact|U|0.0001|1.1131|1.1418|1.4688|3.2330|
|contact|LD|0.0001|1.9837|57.8203|73.1378|176.7524|

## Support / flux内訳

|case|u|rtol|before support ms|after support ms|before flux ms|after flux ms|
|---|---:|---:|---:|---:|---:|---:|
|contact|0.0|0.0001|0.4098|0.4013|0.7613|0.7287|
|contact|0.5|0.0001|0.4200|0.4225|1.4556|1.4106|
|contact|0.0|0.001|0.3839|0.3896|0.6509|0.5835|
|contact|0.5|0.001|0.4088|0.4193|0.9392|0.8942|
|regular|0.0|0.0001|0.0733|0.0456|0.1206|0.0948|
|regular|0.5|0.0001|0.0724|0.0473|0.1313|0.1094|
|regular|0.0|0.001|0.0755|0.0470|0.0980|0.0702|
|regular|0.5|0.001|0.0773|0.0489|0.1067|0.0816|

supportはPreparedと後段探索の合算。段階中央値の和は厳密な時刻配賦ではない。今回は主にsupport/イベント証明の演算費用を削った。積分の許容誤差・差分安全率は変更していない。

## 検証と限界

Native 21/21、Debug physical/integrator/magnitude 3/3 PASS。新しいmagnitude検査は24022有限ケースをquadの独立なsqrt(x²+y²)と比較し、subnormal・overflow・NaN/Infのfallbackも確認する。既存physicalの独立quad中心/800角点の全微分成分チェック、符号・配置基底検査も維持。直接入力324検査、主比較Algebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、公開API36条件、2パラメータ規約の有限差分40チェックを実施。予算不足は証明成功にせずfail closed。value APIのparameter_derivative_evaluations=0を保持。

新規の計算式はdouble。解析的区間Jetは同じ物理式・微分を別の演算順序で包含する。quad側の汎用式は参照/fallbackとして維持する。既存の選択的精度昇格、局所角度精度制御、配置係数共有を保持し、flux結果cacheは追加しない。

高精度参照は同じalgebraic実装系列で、独立な物理的真値とは扱わない。VBMとの差だけでも正誤は決めない。従来からの対称LD点でのNopoly非有限16件をrawに保持し、fresh座標での比較と区別する。接触一様でSinglepoly並み、全体30%削減という目標の達否は上記の測定範囲で判断する。単独のscreen結果を全条件の改善とは扱わない。

verify-final.shで検証・計測を再実行できる。負の試作も保持。最終コードはfinal-source.tar.gz、変更はsource.patch、入力・バイナリ・結果のhashはprovenance.json / SHA256SUMS。既存dirty作業を保持し、commit/push/worktree作成はしていない。

## プロファイル

通常一様の診断用10000評価は、旧版1.236 s / 約3.965G cycles、新版0.872 s / 約2.790G cycles。全呼び出しが収束し表示checksumは一致。旧版のhypot/wrapperは約19%のleaf samplesで、generic interval Jet積も約11%だった。新版ではいずれも1%以上のleaf symbolに現れなくなった。診断にはdebug symbolとperfを使うため、最終速度の根拠は上の計装なし交互測定とする。

初期の単独fast-magnitude/interval-Ray screensは旧リンク対象を含む探索用結果で、変更ごとの独立な因果倍率とは扱わない。最終値は全native対象を再buildした組合せ版。

## 累積比較

kernel-origin.soは角度最適化前のtriple_radial_projection_20261025/kernel.so。以下も同じ入力の交互測定。今回単体のbefore/afterと混同しない。

|条件群|条件数|累積speedup中央値|最小|最大|
|---|---:|---:|---:|---:|
|nearby|36|1.2365x|1.0113x|1.4447x|
|contact|64|1.0699x|0.9908x|1.5505x|

全条件30%削減は未達。通常ケースと単発coldの改善を示す結果ではない。Warmとcold、各profile/toleranceは分けて評価する。同条件のbefore/after比で改善を判断し、別の条件の絶対時間からLD追加費用などを推測しない。

## 代表条件の累積改善

|profile|rtol|before ms|after ms|paired speedup|
|---|---:|---:|---:|---:|
|U|0.001|1.1401|1.0369|1.0876x|
|U|0.0001|1.2426|1.1213|1.1319x|
|LD|0.001|1.3747|1.1560|1.2214x|
|LD|0.0001|2.1396|1.6085|1.3262x|

通常ケースの累積比較（異なる近傍座標）:

|profile|rtol|before ms|after ms|paired speedup|
|---|---:|---:|---:|---:|
|U|0.0001|0.1628|0.1227|1.2992x|
|LD|0.0001|0.2048|0.1575|1.3189x|
|U|0.001|0.1308|0.0896|1.4389x|
|LD|0.001|0.1671|0.1206|1.3834x|
