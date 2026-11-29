# Support状態表示の整理

通常のalgebraic_boundary CPU APIで、値の未収束、種の像の未確認、全域coverage認証の未実施を区別した。既存の認証なしを成功へ変更したり、積分精度を緩めたりしていない。

| status_names | code | 意味 |
|---|---:|---|
| ok | 0 | 既存の総合成功条件を満たす |
| unconverged | 1 | 値の収束条件を満たさない。coverage未認証より優先 |
| support_unproven | 2 | 値が収束しても、種の像の確認が未証明 |
| coverage_uncertified | 3 | 値は収束し種の確認も通ったが、全域coverage認証がない |

LightCurveInfoにseed_support_proven、frontier_discovery_completed、support_requiredを公開。with_diagnostics=Falseやwith_gradient=Trueでも保持する。support_required=Falseの点ではseed/discoveryのfalseを失敗と解釈しない。smooth_source_disk経路のfrontier_discovery_completed=Falseも、半径frontier探索を使っていないことを表す。

all_values_convergedを追加し、値だけの収束確認を可能にした。all_convergedは従来どおり未認証の点でfalse。support_certified、gradient_validや数値候補は変更していない。有限光源倍率の別名プロパティの説明も、algebraic_boundaryは未認証でも積分候補を保持する実装に合わせた。

JAX FFIではseed/discoveryの個別フラグを出力していないため推測しない。そこでは従来の集約support_unprovenを維持し、値未収束の優先順位だけを修正。support_requiredは公開し、細分できない項目はNoneのまま。他バックエンドのsupport契約は変更していない。

## 検証

- tests/regressionとtests/jax_ir: **513 passed, 3 skipped**, 303.27秒。tests.log。
- 関連テスト単独: 32 passed。targeted-tests.log。
- 値収束とcoverage未認証の分離、実際のseed未証明点、値未収束の優先、診断省略時のフラグ、JAX pytreeのmetadata保持を回帰テストで確認。
- 保存した12ケース×両LD×値／値＋微分の**48条件**と比較。倍率・微分はrtol=atol=1e-12で一致、gradient_valid・value_converged・support_certifiedは完全一致。parity.json。
- 同48条件ではok=8608点、coverage_uncertified=4656点、support_unproven=4点（同一seed未証明点をLD有無・両モードで測定）。
- native SHA256は3ec02a99330c161a83d3412b196fa16bf24b753c8b1330aca9b2c8ce54a1e9c7で不変。ソースとbuild-route-unifiedのPython APIの一致を確認。
- git diff --check成功。既存の未コミット作業を保全し、commit/pushはしていない。

変更箇所: python/lcbinint/__init__.py、docs/python/AccuracyControl.md、tests/regression/test_algebraic_boundary_unified.py、tests/regression/test_binary_caustic_enclosure.py。

今回直したのは状態の混同と公開診断。全域のimage support認証機能を実装したという意味ではない。新しいcode=3を扱う呼出側は、status==OKを厳格な総合成功条件として維持し、値の収束だけを使う場合は明示的にvalue_convergedを選択する。
