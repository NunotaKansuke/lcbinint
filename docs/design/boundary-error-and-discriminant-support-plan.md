# 境界情報による誤差評価と判別式によるsupport・seed判定の計画

作成日: 2026-10-12  
状態: caustic因子の高速評価、代表probe実験、局所像の包含・一意性検証付き追跡を実装し、限定した入力で測定済み。面積積分の受理保証、局所適応積分、公開経路の統合は未完了。  
ブランチ: `feature/boundary-error-and-discriminant-support`  
派生元: `master@b51c00c566667fc2ed1fe640543219f480642002`

2026-10-12追記: critical curveの既存像位置を再利用するseed経路と、局所的に
計算を追加するfallbackを実装した。seed開始数によってBennett Eq. (15)の適用が
変わる古いguardを特定し、実際のrunの分岐・合流による実験用guardを追加した。
限定pilotでroot削減と総時間改善が出たが、連続critical arcの網羅性検証は未完了。
標準経路へは昇格しない。記録: [critical-seed-and-incremental-fallback-report.md](critical-seed-and-incremental-fallback-report.md)。

実装と測定の記録: [boundary-support-prototype-report.md](boundary-support-prototype-report.md)。段階1の初期診断経路を追加した。段階0の全誤差上限とsupport網羅性の導出は継続課題。

次段階の記録: [discriminant-filter-report.md](discriminant-filter-report.md)。丸め誤差filterと区間fallbackを実装し、限定したpilotで像数判定の費用がroot solveを下回った。代表seedの省略は未導入。

代表化の実験: [representative-probes-report.md](representative-probes-report.md)。保証を試みるrectangle評価は今回の群を確定できなかった。未保証のcount-only診断ではroot数を約6割減らしたが、polarの値が変化した。defaultへの統合は未受理。

polarの原因切り分け: [polar-seed-grid-report.md](polar-seed-grid-report.md)。seed集合によって角度格子が変わっていた。像半径の幾何上限に基づくseed非依存格子を実装し、限定したpilotの768 epochでroot省略の有無による値の差が消えた。代表選択の網羅性と新gridの独立精度評価は未完了。

接続判定の記録: [caustic-probe-links-report.md](caustic-probe-links-report.md)。5配置で条件付きpolyline経路と区間判別式による接続確認を測定した。前者は値一致だが総時間が悪化、後者は全件fallback。caustic因子Kの全式はexact algebraで導出済み、nativeでの評価は未実装。

最新の高速化実験: [caustic-factor-and-continuation-report.md](caustic-factor-and-continuation-report.md)。exact座標移動と係数cacheで判別式を多くの配置で約0.43 µsへ短縮した。Krawczyk検証付き像追跡で完全probe solveの全体合計は14.7%に減ったが、総時間は0.1〜12%悪化。一部配置の20%目標、10%以下目標、総時間の高速化は未達。defaultへの統合は行わない。

## 1. 目的と制約

有限光源の精度を保ちつつ、初期`nbin`、境界近傍の積分仕事量、support probeの完全root solve、軌道運動時のcaustic再計算を減らす。

- 初期解像度の選択と計算結果の受理を分離する。予測器が外れても受理判定で検出できる構成にする。
- 本番の誤差推定・受理に、`nbin`を増やした全体再積分やRichardson外挿を使わない。
- 追加計算は誤差・幾何の不確実性が大きい局所領域に集中し、既存の値・境界探索・lens map評価を再利用する。
- 像成分の網羅性と積分誤差を別に評価する。像数の一致だけでsupportの完全性を受理しない。
- 推定誤差、証明された誤差上限、検証で得た経験的coverageを区別する。
- 最初の対象はnative C++のbinary lensと円形光源、uniform/linear limb darkening。staticと既存のorbital-motion経路を対象とする。tripleへの判別式の一般化と微分の精度保証は別の検討事項とする。

オフライン検証では、高解像度計算・独立手法・収束確認を参照値の品質確認に使う。本番の受理処理には持ち込まない。

## 2. 現在の実装と接続点

以下の位置・挙動は上記baselineに対応する。

| 項目 | 現在の処理 | 接続点 |
| --- | --- | --- |
| 自動`nbin` | toleranceと一部Apointから経験式で一度選ぶ。q、rho、caustic distance、LDの引数は解像度式で未使用 | `finite_source_magnifier.cpp:7394`の`calibrated_binary_resolution` |
| 自動binaryの受理 | 主にsupport成立を利用。局所area indicatorは解像度を再選択する制御にはなっていない | 同ファイルの`fixed_inverse_ray_binary` |
| 境界補正 | Bennett Eq. (11–14)、outer-coordinate Eq. (15)。`delta_c=0.15`、topology guardあり | `bennett_integration.hpp`、Cartesian/polarのrun処理 |
| support probe | probeごとに完全に像を解き、像数と全像位置を同時に消費する | `append_certified_component_seeds`、`resolve_certified_probes` |
| 幾何の網羅性 | caustic polylineとdisk内の距離極値、そのnormal/tangent方向のprobeを使う | `component_certificate.hpp`、`component_certificate.cpp` |

既存certificateの連続幾何に関する論拠と、polyline近似・浮動小数点での実装保証は区別して監査する。既存の`support_proven`という名前だけでvalidated numericsの保証が成立したと解釈しない。

## 3. 確認した先行研究とコード

### 現行fillとseed設計の区別（2026-10-12追記）

Cartesianの標準経路は改造済みのdeterministic multi-run fillであり、旧walkerの
parity制限をseed削減の障害として扱わない。`LCBININT_CARTESIAN_FILL=legacy`
またはunsorted診断でのみ旧経路を選ぶ。標準fillは到達した格子連結成分を
最後まで走査するので、各成分に一つの到達可能なseedを残すことが目標となる。
既存probe ladderはfill改造以前の全probe求解を維持しており、削減対象はここである。

source-domainの像数判定と代表位置の求解を分離し、同じcaustic-free領域に属する
probeは代表位置の求解を共有する。証明は群単位で一度だけ準備し、その費用を
含む総時間で判断する。旧walkerの再改築は今回の作業ではない。
連続像の接続証明と格子上の到達性、polarのseed非依存角度格子はそれぞれ確認する。

今回の共有証明の測定は [shared-probe-certificates-report.md](shared-probe-certificates-report.md)
に記録する。

### Bennett (2010)

[An Efficient Method for Modeling High Magnification Planetary Microlensing Events](https://arxiv.org/abs/0911.2703)

- §2.1: 通常のlimb近傍に現れる定数項と平方根項に合わせた境界積分則。`delta_c`による安定化分岐がある。
- §2.3: orbital motionではcaustic再計算が高くなるため、光源境界上の像数から追加像を見つけ、gridを作る代案を述べている。
- 二次精度の局所的な論拠は、任意の幾何・解像度での誤差上限ではない。

### Bozza (2010) と VBMicrolensing

[Microlensing with an advanced contour integration algorithm](https://arxiv.org/abs/1004.2796)、[VBMicroLensing: three algorithms for multiple lensing](https://arxiv.org/abs/2410.13660)

- source limb上で像を求め、位置と微分によるparabolic correctionと局所誤差推定を使う。
- 誤差の大きい輪郭区間だけを細分化する。
- polynomial経路ではghost rootsの接近を使い、サンプル間に隠れた短いcrossingを探す。Nopoly経路は異なるroot探索を使うため、ghost-rootの説明をそのまま適用しない。
- これらの推定量は局所展開と危険な状況の検出に基づく。全配置に対する厳密上限として採用しない。

確認したローカルcheckout:
`/rogue1_8/nunota/moasarc-ecosystem/forks/VBMicrolensing`、commit `49d8ac969f754beb5ae990a9fa40db8df3a10082`。
`VBMicrolensing/lib/VBMicrolensingLibrary.cpp`の`BinaryMag`、`NewImages`、`OrderImages`、`MultiMag`、`BinaryAstroLightCurveOrbital`を参照。
有限光源・orbital-motionの上記経路はcaustic全体の事前計算に依存していない。source limbでのlens equation inversionとimage-planeからのinverse ray shootingは区別する。

### Dominik (2007)

[Adaptive Contouring](https://arxiv.org/abs/astro-ph/0703305)

- §3: adaptive gridで輪郭を見つけるには、像と穴を見落とさないseedが必要。
- §4: 輪郭が通るセルの面積和による面積誤差上限を述べる一方、実際の誤差を大幅に過大評価すると指摘する。
- 本計画の区間評価案では、cornerの内外一致からセル全体を分類せず、セル全体のenclosureを要求する。

### Asada・Kasai・Kasai (2002)

[Algebraic Properties of the Real Quintic Equation for a Binary Gravitational Lens](https://arxiv.org/abs/astro-ph/0211390)

実五次方程式の判別式を、caustic因子と縮約の退化因子に分ける。現在の複素五次式の判別式をそのまま物理像数判定に使わない。座標変換、軸上・原点・退化配置、有限精度での符号判定を別途導出する。

### Daveの公開コードとの対応

[golmschenk/eesunhong](https://github.com/golmschenk/eesunhong)、確認commit `473f002cd54a87950fb641ae46123af86228edbf`。
`src/bilens.f`と`src/microcurve_rvg4Rtpar.f`ではbinaryのroot solve、`critical()`によるcaustic計算、追加seedとray shootingを確認した。
引用されたtriple・OGLE-2007-BLG-349のlimb探索と25%の追加コストは、この公開版からは検証できていない。設計の動機として扱い、速度目標や実装済みの根拠には使わない。

## 4. 誤差評価の設計候補

### 4.1 初期解像度と受理条件

初期`nbin`は積分仕事量の予測であり、証明ではない。まず既存の選択を使って新しい推定量を観測し、推定量の性質が分かってから初期`nbin`を下げる。

受理には、supportの成立と、全誤差予算の成立を要求する。予算には内側積分、outer-coordinate積分、境界位置、LD、浮動小数点評価を含める。source fluxで規格化したmagnificationの単位へ揃える。

現在のAPIの予算は`max(atol, reltol * max(abs(A), 1))`。まずこの契約との対応を固定する。真値に対するrelative保証を宣言する場合は、候補値Aを使うだけではなく、保証区間の下限などから十分条件を作る。規格化fluxにも不確実性があれば伝播する。

### 4.2 Bennett補正後の残差

通常の横断境界では、境界から内側への距離tに沿う輝度と必要な座標Jacobianを含む積分対象を

`f(t) = a + b sqrt(t) + r(t)`

と分ける。Bennett則をQ、低次モデルをmとすると、局所誤差を次の二つに分ける。

1. 既知モデルの誤差 `integral(m) - Q(m)`。通常分岐で消える項と、guard分岐で残る項を明示する。
2. 残差の誤差 `integral(r) - Q(r)`。lens mapの微分、境界位置、近傍サンプルから評価する。

厳密化の入口は、Qの積分重みをw_jとして

`|integral(f) - Q(f)| <= |integral(m) - Q(m)| + integral(|r|) + sum_j |w_j| |r(t_j)|`

を使い、残差と係数をvalidated enclosureで押さえる方法。これは設計候補であり、安く狭い上限が作れることは未証明。負の重み、境界位置のbracket幅、one-node run、`delta_c`分岐も含めて導出する。

補正量の絶対値をそのまま残る誤差にしない。平方根モデルが正確な場合に残差が小さくなることを必須の解析チェックにする。

### 4.3 境界形状と局所細分化

image-planeの境界を`F(x) = |lens_map(x) - source_center|^2 - rho^2 = 0`で扱う。
既存の交点・bracket・runを再利用し、勾配と曲率が安定に評価できる区間では、境界近似の残差から面積・flux誤差を評価する。

- 内側方向の誤差が大きい場合は、そのrun内の積分を細分化する。
- 行方向・phi方向の誤差が大きい場合は、その外側区間だけ追加する。
- 新しい局所点の追加時は親の寄与を子の寄与に置換し、既存点を再利用する。
- 既存Eq. (15)が拒否するsplit/merge、接線接触、非横断境界などは通常の局所展開で受理しない。
- `det J = 0`だけで通常モデルの可否を決めず、Fの勾配と走査方向の横断性を確認する。

局所細分化の境界で積分の重複・隙間・重みの不整合が起きないよう、所有領域を明示する。

### 4.4 区間評価による保証

セル全体のlens mapを区間評価し、完全内側・完全外側・未確定に分類する。lens poleを含むセル、全像を囲む有限領域、領域外の除外も保証の対象にする。

uniform sourceでは未確定セルの面積からflux区間を作れる。LDでは内部の輝度変動も評価する。Bennett値Qを受理する場合の上限は、flux enclosure `[F_lo, F_hi]`から`max(|Q-F_lo|, |F_hi-Q|)`とする。負の積分重みがある場合も、単に区間幅をQの誤差として使わない。

滑らかな境界・一様幅hでは未確定セル面積は概ね境界長×hとなり、二次の積分誤差より遅く減る。そのため粗い面積上限だけで`nbin`削減を期待しない。通常境界では補正後残差のenclosureを狭め、難しい局所領域ではセル細分化を使う候補を比較する。

## 5. support・seedの設計候補

### 5.1 既存caustic幾何を使った像数判定の分離

最初は既存のcausticとprobe生成を使う。判別式の評価結果は`3 images / 5 images / unresolved`とし、符号が数値的に確定できない場合は完全root solveへ戻す。high precisionとroot solveの使い分けもコストで判断する。

ただし、countとseed生成のcallbackを分けるだけではroot solve削減は成立しない。どのprobeを代表として残せば各成分に像位置が供給されるかを導出する。

- 同じ像数でも離れた領域があるため、像数だけでprobeをまとめない。
- 最初は同一領域への経路が確認できたprobeだけをまとめる。
- 代表probeで求めた全物理像をseedとして使い、supportと積分領域がbaselineと同等であることを確認する。
- countの数値的確定と、領域の網羅性の確定は別の状態として記録する。

この段階ではcaustic再計算コストは残る。root solveの削減効果だけを評価する。

### 5.2 caustic全体の事前計算を避ける探索

次に、判別式のcaustic因子をsource diskまたはその近傍で評価し、必要な領域・交差だけを探索する。

光源の縁の疎な点の符号比較だけでは受理しない。次を含む網羅性の論拠が必要。

- サンプル間に入射と退出が共にある短いcrossing。
- 接線接触や偶数重根による符号変化のない接触。
- disk内に閉じ込められたcaustic loop・領域。
- 同じ像数を持つ複数の離れた成分、cusp近傍の細い領域。

候補は、limb上の零点の検証付き分離と、disk内部のzero set/領域の区間探索。全causticのparameterizationは避けられても、局所幾何探索が必要であり、安くなることは未確定。
十分な網羅性を確認できない配置は既存のcaustic経路へ戻し、その発生率とコストを記録する。

## 6. 実施順序と完了条件

| 段階 | 成果物 | 次へ進む条件 |
| --- | --- | --- |
| 0. 契約と導出 | 局所誤差の分解、Bennett各分岐の残差式、判別式の座標・退化条件、診断仕様 | 仮定、未解決条件、保証できる領域が文書化される |
| 1. 観測用prototype | 既存結果を変えず局所推定量・判別式count・コストを記録する診断経路 | 通常・難例で不足する情報と推定器の失敗を特定する |
| 2. countと代表seed | 既存causticを使う分離経路、退化時のfallback | countの不一致と像成分の見落としがなく、代表選択の論拠とroot削減を示す |
| 3. 局所積分 | 既存点を再利用するrun/外側区間の細分化、誤差状態の分離 | toleranceを保ち、全体再積分なしで小さい初期`nbin`の利益を示す |
| 4. 検証付き受理 | 作用域を限定した残差上限・interval enclosure | support、flux、roundoffを含む上限の根拠が成立する |
| 5. 局所support探索 | caustic全体計算を避ける探索、既存経路fallback | 短いcrossingとdisk内部成分の網羅性を示し、orbital-motion総時間を改善する |
| 6. 統合判断 | 独立holdoutの精度・速度・失敗率report | 通常ケースとtailの両方を確認後、適用領域とdefault化の可否を判断する |

誤差評価と判別式の導出は独立して進められる。数学的上限が高コストなら、推定器として有効な部分と保証経路を区別して結果を残す。実装できたことを保証達成としない。

## 7. 検証と速度評価

### 数値・幾何の確認

小さい代表集合から開始する。既存recal2026の入力・参照値・censoring情報を再利用し、足りない幾何だけ追加する。

| 対象 | 必要な配置・確認 |
| --- | --- |
| 局所積分則 | 定数、平方根、次の残差項、境界位置のずれ、`delta_c`の両側、one-node run |
| image boundary | 滑らかな輪郭、fold、cusp、grazing、split/merge、outer endpoint |
| 判別式 | close/resonant/wide、qの小さい配置、軸上・原点・縮約の退化、causticの両側・直上 |
| support | centerが外でlimbだけ交差、非常に短い交差、複数成分、disk内のloop、大きいrho |
| flux | uniform/linear LD、内部積分と境界誤差を分けた確認 |
| trajectory | staticとorbital motion、幾何が毎epoch変わる入力 |

countは独立に検証された高精度root solveと照合する。fluxはanalytic limit、独立実装、参照品質を確認した高解像度値を使う。有限集合の一致は数学的証明の代わりにしない。参照値が不足する行は未確定として残す。

検証付き上限は、参照区間を考慮した上で上限違反を検出する。保証を称する経路の上限違反は一件でも未解決として扱い、経験的安全係数で隠さない。

### 測る項目

- 精度: 真の誤差の参照区間、推定値、保証上限、過小推定、未確定・fallback・失敗。
- 積分仕事量: 初期`nbin`、実lens-map評価数、追加点・セル、境界探索回数、再利用率。
- support仕事量: 判別式評価数、数値未確定数、完全root solve数、代表probe数、成分数。
- 時間: root solve、判別式、caustic構築・局所探索、積分、全epoch、全light curve。
- 分布: medianだけでなくp90/p99、難例の最大コスト。小さい`nbin`だけを速度の証拠にしない。

baselineと候補で入力、tolerance、precision、build、thread数、ハードウェア、タイミング範囲を揃える。手法を個別に無効化した比較も行い、効果を帰属する。

staticのcaustic再利用とorbital motionの幾何更新を分け、cold/warmの両方を記録する。結果cacheを含む同一入力の反復でroot計算時間を測らない。既存`probe_timing.py`は同一入力のwarmup/反復と旧counter参照を先に監査し、計算を実際に実行したcounterを確認する。

倍率の達成値はまだ設定しない。独立holdoutで要求精度を保ち、定義したworkloadの総時間を改善したことを統合条件とする。難例の悪化・fallbackを省いて速度を報告しない。

## 8. 成果物と判断の記録

導出と設計更新は`docs/design/`、再現scriptは既存の`tests/diagnostics/recal2026/`、測定結果は`tests/diagnostics/results/recal2026/`の専用出力先へ置く。
baseline/candidate commit、dirty diff、実際のimport先、入力、実行command、参照品質、timing条件を保存する。

次の実作業は、既存caustic certificateを利用する成分ごとの代表probe選択と、Bennettモデル残差に含まれない剰余・外側積分誤差の評価。代表seed削減には成分の網羅性と離散gridの到達性の論拠が必要。default変更、既存係数の再fit、triple/JAXへの展開は、対象経路の検証結果を受けて判断する。
