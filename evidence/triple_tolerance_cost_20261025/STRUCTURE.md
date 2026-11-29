# 処理構造と今回の範囲

直接一点積分、atol=0、rtol=1e-3/1e-4、uniform/u=0.5。正規化・入力変換は計時外、seed/support構築と積分は計時内。CPU0、1 worker。値のキャッシュは追加していない。

## Binary と triple の対応

Binary の現行入口は finite_source_magnifier.cpp → make_caustic_aware_binary_seeds → exact_support_detail::radial_plan / seeded radial frontier。quartic の安い根数判定、空区間判定、root-pair continuation と nested Fejer の評価値再利用が主な省力化。D14 holonomic の歴史経路は対象外。現行 binary の degree-14 support polynomial は別物であり現役。

Triple は PreparedRegularSupport の caustic tree / image-branch IFT 証明、適用できなければ radial_event_plan の二変数 Bernstein 探索。その後に event orientation から半径区間の交点数を求め、angular continuation と nested radial/angular integration に進む。全イベントを拾った証明と値の誤差推定は別の役割。

Binary の既存実測 evidence/boundary_integral_internal_profile_20261019 では、uniform 141点について seed 10.150ms、半径探索3.040ms、積分4.453ms。安いquartic判定18474回、Sturm3回。この数値は過去の別入力・別許容誤差の結果で、今回の triple/VBM 比率に混ぜない。今回確認したのは対応する現行コードと既存測定の処理内訳。

## 許容誤差と誤差構造

両rtolは loose_value の同じ経路を選ぶ。最小仕事量と離散的なレベル増加、許容誤差に依存しない全域証明があるため、速度が10倍違う必要はない。個々の elapsed time の逆転だけでは誤差推定の不具合とは言えない。

独立の f0/fh radial differences と interpolation detail floor、内側angular誤差、endpoint幾何誤差、event annulus誤差を合計する。差の安全係数2とdetail floor 0.125は保持。Binary の hybrid estimator は detail decay の判定と組になっており、その小さい側の式だけを移植しない。

## 変更

* 完全なevent countと負のmembership witnessがある交点ゼロ区間では中点workspaceを構築しない。交点ゼロでもfull circleの可能性があるのでmembership判定を必須とする。
* 値の初期radial評価は1点と3点のnested差から始める。失敗すれば同じworkspaceに7点以降を追加。gradientの初期規則を変更しない。
* Uniform sourceで寄与ゼロのfh interpolation detailを計算しない。
* 接触complement探索は安いBernstein除外の後にcomponent disk判定する。判定内容は同じ。

raw診断は audit.json の diagnostic: rtol limb refinements h_splits normalized_quadrature_error normalized_endpoint_error event_error。値は各case内の同一入力で比較する。
