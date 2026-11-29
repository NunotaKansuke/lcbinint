# support_unprovenの実装追跡

## 結論

「実際には成功しているのに、厳しい閾値が失敗と判定している」という説明は正確ではない。現在のalgebraic_boundary積分経路は、グローバルな積分領域網羅性を認証する成功分岐を持たない。coverage_certifiedはfalseで初期化され、trueへの代入が存在しない。従って種の像の確認・局所領域探索・積分収束が成功してもsupport_unprovenになる。値の不正を検出した状態とは区別が必要。

ただし、種の像の確認が実際に未証明の点も存在するため、一律にフラグをtrueへ変える根拠はない。

## 1. フラグの流れ

- seeded_radial_frontier.hpp:51: SeededFrontierStatsのdiscovery_completedとcoverage_certifiedはfalseで初期化。
- 同:440–443: 発見したセルと外側境界の解決状況からdiscovery_completedを更新するが、coverage_certifiedは更新しない。
- 同ファイル先頭に「seed-anchored radial marching」「successful quadrature is NOT a proof of radial-support completeness」と明記。require_bound=trueならbound_unavailableで終了する（75–79）。局所探索と全域証明は意図的に別扱い。
- fused_gradient.cpp:70: frontier.coverage_certifiedをsupport_certifiedへコピーする。
- finite_source_magnifier.cpp:7608: 値のみ経路も同じcoverage_certifiedをintegral_support_certifiedへコピーする。
- 同:7626: converged = value_converged && seed_support_proven && integral_support_certified。
- python/bind_lc.cpp:549–551等: 上記をそのままfully_converged、support_certified、seed_support_provenとして公開。
- python/lcbinint/__init__.py:939–954: fully_convergedならOK、そうでなく積分経路かつsupport_certified=falseならSUPPORT_UNPROVEN。値が収束していてもこの表示となる。

コード上は閾値変更でcoverage_certified=trueへ遷移する道がない。現在の値側・接線側のseeded_radial_frontier/seeded_boundary_events双方を検索し、trueへの代入がないことを確認した。Git上でもこの構造はe740210b（Finalize algebraic-boundary value and tangent backend）に既に存在する。今回の比較のために導入した厳しい閾値ではない。

## 2. 種の像の証明は別に実装されている

seeded_radial_frontier_value.hpp:20のmake_caustic_aware_binary_seedsから、finite_source_magnifier.cpp:6723のcached_binary_image_seeds、同:3432のaugmented_image_seedsへ進む。

光源中心の像に加え、カースティックの各領域を拾う追加probeで像を種として加える。component_certificate.hpp:154のresolve_certified_probesは、各カースティック極値の法線・接線の両側で物理像数が変わったかを確認する。未解決の幾何、像数変化が観測できない極値が残る場合、seed_support_proven=falseとなり得る。これは実際に入力に依存する判定で、coverage_certifiedの定数falseとは違う。

ただし、この種判定がtrueであることから、別の半径方向探索と角度積分の全域網羅性まで自動的に証明されたとは現在の実装は扱っていない。カースティックpolylineを用いる種の確認、各半径での角度根数、半径帯の探索の正しさを結ぶ保証が必要。

## 3. 半径探索で確認している内容と、確認していない内容

seeded_radial_frontier.hpp:112以降:

- 各seedの像位置から半径を得る。
- 試した半径で境界quarticの根数を計算し、像が存在するかを判定する。全周の像も符号で検出。
- seedから内外へ半径を進め、空になる境界を二分法と局所fold方程式で絞る。
- 半径帯を併合し、観測した根数変化や既存積分nodeから局所的な補修をする。
- 探索セルと端点が解決できればdiscovery_completed=true。

確認できた半径・局所端点の情報は使うが、全半径範囲の未探索区間について全境界イベントが列挙できたという認証は生成しない。seedのない離れた帯、観測点間の狭い構造が存在しないことを、局所的な積分誤差推定だけでは保証できない。これは可能な見落としの機構であり、今回のケースで実際に見落としたという観測ではない。

## 4. smooth_source_disk経路でもfalseを固定

source_disk_gradient.hppのevaluateは、カースティック包絡から光源円盤までのclearanceで滑らかさを確認し、サンプルの像数も中心と一致することを確認する。値の積分は次数差で収束判定する。

しかし同:128でsupport_certified=falseを明示的に代入する。呼出側はsmooth_chart成功時にseed_support_proven=trueを設定する（finite_source_magnifier.cpp:7571）が、integral_support_certifiedはfalseのまま。frontier_discovery_completedもfalseになるが、これはこの経路で半径frontier探索を使っていないためで、探索失敗を意味しない。

局所的な滑らかさ・像数の整合性という既存情報と、現在の総合supportフラグの契約が分離したままである。ここは今後、どの前提で網羅性を保証できるかを限定して契約を整理する余地がある。ただしclearanceは像数が変わらないことを示す条件で、根solverの全像回収まで同一の証明ではない。

## 5. 現在の12ケースで生フラグを追試

元のpaired LD比較と同じ入力・native、tol=rtol=1e-3。12ケース、LD有無、値のみ／値＋微分の全48条件でraw diagnosticsを保存した。集計は実際にalgebraic_boundary積分へ入った点のみ。

| 条件 | 積分点 | 値収束 | seed確認成功 | frontier探索完了 | 領域認証 | fully_converged |
|---|---:|---:|---:|---:|---:|---:|
| LDなし・値 | 1169 | 1169 | 1168 | 1169 | 0 | 0 |
| LDなし・値＋微分 | 1169 | 1169 | 1168 | 1161 | 0 | 0 |
| LDあり・値 | 1161 | 1161 | 1160 | 1161 | 0 | 0 |
| LDあり・値＋微分 | 1161 | 1161 | 1160 | 1154 | 0 | 0 |

値＋微分でfrontier探索完了が少ない分はsmooth_source_disk経路。両LDに共通するseed未証明の1点はstratified_00のt=0.075。ここはseed判定自体も未証明で、単に最終フラグが固定falseというだけではない。

case117は27/27でseed確認成功。値＋微分では4点がsmooth_source_disk、残り23点がradial_frontier。値の積分は全27点収束したが、全27点で領域認証はfalse。

## 6. API表示上の影響

support_unprovenは現状「失敗を観測した」状態と「認証機能を通っていない」状態を区別しない。all_convergedはstatus==OKのみを成功扱いするため、値が収束しseedも揃った積分点もfalseとなる。

さらにstatusの選択順では領域未証明が値未収束より優先されるため、厳しい設定でBudgetExceeded/InnerAccuracyLimitedになっても上位statusはsupport_unprovenになり得る。value_convergedとstopは別に必ず確認する必要がある。これが一つのラベルで状況を読みにくくしている。

## 次に変更するなら

閾値の緩和やfalseの一括true化ではなく、まず値収束・seed確認・領域認証未実施・実際の幾何未解決を分けて表すべき。認証をtrueにできる経路は、smooth diskや特定の半径帯のように前提を限定して、既存検査から導ける範囲を別途検証する。境界イベントや未探索帯まで含む一般の場合は、global completenessの検査が必要。

今回行ったのは実装追跡と診断のみ。productionの判定・デフォルト・フラグは変更していない。

再現: 既存myenv Pythonでprobe.py。summary.json、各ケースのnpzに全生フラグ、provenance.jsonにnativeとscript hashを記録。現在のnative hashは元の比較と一致。領域網羅性や微分精度の独立認証を達成したという報告ではない。
