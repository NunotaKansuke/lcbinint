# Triple: 共有境界多項式による端点の符号証明

各根の両端で繰り返していた物理式の区間評価を、共有した境界多項式の符号filterで先に処理する。符号が確定しない端点だけ従来の物理式による証明へ戻す。完全性・精度・pole除外・cache identityの条件は[ALGORITHM.md](ALGORITHM.md)。

Baselineは直前のtriple_angular_adaptation/kernel.so。同じ入力、CPU0、数値worker1、atol=0、準備済みgeometry。support構築と積分は計時内、コンパイルは計時外。最終計測中のビルドなし。

|条件群|条件数|paired speedup中央値|最小|最大|
|---|---:|---:|---:|---:|
|nearby|36|1.0026x|0.9146x|1.1105x|
|contact|64|1.0109x|0.9423x|1.5105x|
|cold|36|1.0039x|0.9242x|1.1823x|

各条件の交互測定比。coldは新規PreparedRegularSupportの初回support構築を含む（オブジェクトの構築・破棄自体は両方式で計時外）。1付近の差は改善とは断定しない。一部grazingは従来探索も残り遅くなる。

## VBM 3方式との比較

同じ8個の異なる近傍座標を2巡、5方式の順序を回転・反転。各16回の中央値、ms。Uは一様、LDはlinear u=0.5。全方式同じrtol、atol=0。5回warmup後。

|case|profile|rtol|Algebraic|Singlepoly|Multipoly|Nopoly|
|---|---|---:|---:|---:|---:|---:|
|regular|U|0.001|0.1895|0.1541|0.2098|0.3397|
|regular|LD|0.001|0.2081|0.1696|0.2399|0.4041|
|regular|U|0.0001|0.2231|0.2668|0.3840|0.6476|
|regular|LD|0.0001|0.2520|0.2940|0.4167|0.7084|
|contact|U|0.001|1.1328|0.6771|0.8758|1.9877|
|contact|LD|0.001|1.6499|12.8773|17.3122|40.3517|
|contact|U|0.0001|1.2128|1.1555|1.5635|3.6184|
|contact|LD|0.0001|2.2972|59.3173|76.4961|182.5031|

## Support / flux内訳

|case|u|rtol|before support ms|after support ms|before flux ms|after flux ms|
|---|---:|---:|---:|---:|---:|---:|
|contact|0.0|0.0001|0.3124|0.3085|0.6302|0.5764|
|contact|0.5|0.0001|0.3807|0.3700|1.4614|1.4855|
|contact|0.0|0.001|0.3032|0.3094|0.5252|0.4957|
|contact|0.5|0.001|0.3231|0.3248|0.8464|0.8474|
|regular|0.0|0.0001|0.0677|0.0628|0.1047|0.1182|
|regular|0.5|0.0001|0.0727|0.0764|0.1272|0.1317|
|regular|0.0|0.001|0.0672|0.0678|0.0849|0.0833|
|regular|0.5|0.001|0.0636|0.0675|0.0908|0.0926|

supportはPreparedと後段探索の合算。段階中央値の和は厳密な時刻配賦ではない。今回はsupportイベント探索や積分点を変更せず、積分内での境界根の証明を軽くした。

## 検証と限界

Native 19/19、Debug radius/integrator/point_sign 3/3 PASS。新しいpoint_sign検査はdouble/80-bitの係数包含と符号を、quad区間の独立な物理式と比較する。近接根・両chart・非有限係数のfail closedも確認。直接入力324検査、主比較Algebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、公開API36条件、2パラメータ規約の有限差分40チェックを実施。予算不足は証明成功にせずfail closed。value APIのparameter_derivative_evaluations=0を保持。

通常の端点予算ではdouble、1e-10未満の厳しい端点予算ではhardware 80-bitの係数filterを使う。判定不能な符号は従来の物理区間へfallback。quad積分やparameter derivativeは追加していない。初回64回の非空継続ではfilter表を作らず、短い通常ケースの固定費を抑える。

高精度参照は同じalgebraic実装系列で、独立な物理的真値とは扱わない。VBMとの差だけでも正誤は決めない。従来からの対称LD点でのNopoly非有限16件をrawに保持し、fresh座標での比較と区別する。接触一様でSinglepoly並み、全体30%削減という目標の達否は上記の測定範囲で判断する。単独のscreen結果を全条件の改善とは扱わない。

verify-final.shで検証・計測を再実行できる。負の試作も保持。最終コードはfinal-source.tar.gz、変更はsource.patch、入力・バイナリ・結果のhashはprovenance.json / SHA256SUMS。既存dirty作業を保持し、commit/push/worktree作成はしていない。

## 採用しなかった試作

物理式自体を誤差半径付き演算で評価する直接置換は38000検査を通ったが、既存の区間式より約1.5倍遅くなり除外した。多項式filterのdoubleだけの版は一様では有効だが、厳しい端点予算では判定不能が増えてLDで追加費用が残った。doubleとhardware-80のmicro-ablationはpolynomial.log、統合試作はscreen-integrated.log / screen-wide.logに保存する。

## 累積比較

kernel-origin.soは角度最適化前のtriple_radial_projection_20261025/kernel.so。以下も同じ入力の交互測定。今回単体のbefore/afterと混同しない。

|条件群|条件数|累積speedup中央値|最小|最大|
|---|---:|---:|---:|---:|
|nearby|36|1.0128x|0.9010x|1.1922x|
|contact|64|1.0169x|0.9612x|1.5229x|

32継続で表を作る最初の版は36半径の対称LD例で約45%遅くなり、採用しなかった。trial-threshold32/に全rawを保持。64継続まで表を作らず、未使用表のstorageをshared immutable pointerへ変えた版を最終検証した。

全条件で30%削減したという結論ではない。通常ケースはほぼ変化しない。接触一様やLDの改善も条件別の分布で評価する。
