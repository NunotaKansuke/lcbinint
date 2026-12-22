# 引継ぎ: 代数境界勾配の信頼性フラグが落ちる接触ケース

作成日: 2026-10-18
対象 checkout: `experiment/algebraic_boundary`
対象 commit: `a66ebfa242882ac3a489165abf9ec1536b802600`（作業ツリーは既存変更あり）

## 要約と現在の状態

対象ケースでは、ネイティブ `LightCurve(..., with_gradient=True, jax=False)` が有限な増光率と有限な勾配候補を返す。値は `status=0`、`value_converged=true`、`support_certified=true` だが、勾配の `gradient_valid` は `false` になる。API は候補をゼロや `None` に置き換えず、信頼性フラグと別に返す。ただし公開値は primal の値計算から、勾配は ForwardJet 候補から来るため、このケースでは両者が同じ再構成ではない。

現時点の原因は、光源縁付近で画像境界の角度方向の交差がかすめることと、動く積分端点を微分する陰関数系が悪条件になること。これらを検出する構造チェックが発火している。これは勾配の数学的な不存在を証明するものではない。一方、同じ値エンジンの有限差分と合わない成分があるため、この候補を高精度勾配として扱う根拠もない。

## 既存修正と公開 API の実際の返却経路

ここはコミット履歴だけではなく、公開 API までの値と勾配のデータ経路で判断する。

- `65faef7a` はこの checkout の祖先で、case117 の記録も追加している。ただし変更対象は `holonomic_gradient` の close-root replay であり、今回の `LightCurve(..., with_gradient=True, jax=False)` が使うネイティブ代数境界 ForwardJet / IFT 経路ではない: [commit の変更一覧](../evidence/holonomic/case117_near_limb_20261016/README.md#L9)。
- `54781b3a` はこのブランチの祖先ではない。ただし「そのコミットが祖先でない」ことだけで修正の不在とは判定できない。現カーネルにも、構造的に信頼できる行では `mag_j.value` とその ForwardJet 勾配を組にする処理がある: [カーネル内の処理](../src/lcbinint/magnification/algebraic_boundary_autodiff.cpp#L547)。
- 公開ネイティブ API の binding は、そのカーネルが返す `jacobian.magnification` を公開値に使っていない。`compute_algebraic_boundary_value_gradient` は `jacobian` と別の `FiniteSourceResult value` を受け取り、`mu` は `value.magnification` から、勾配は `jacobian.jacobian` から作る: [binding の呼び出しと値の選択](../python/bind_lc.cpp#L543)、[勾配候補の写像](../python/bind_lc.cpp#L624)。さらに深い積分経路では `value.magnification` に `jacobian.primal_magnification` を格納する: [FiniteSourceMagnifier](../src/lcbinint/magnification/finite_source_magnifier.cpp#L7624)。したがって、今回の `gradient_valid=false` のケースでは、`54781b3a` と同じカーネル内処理があっても公開値と返却勾配候補は同じ再構成にならない。
- この計測に使った作業ツリーでは、有限な候補を `gradient_valid=false` のときにも保持する変更が未コミットで入っていた。記録した勾配実装と finite-source caller の SHA-256 は、今回確認した作業ツリーのファイルと一致する。これは候補を返す変更の確認であり、公開値を `mag_j.value` に置き換える変更ではない。

よって正確な結論は「case117 の Holonomic 修正は別経路。ForwardJet の値・微分を組にする処理は信頼可能なカーネル行にはあるが、現在の公開 native API は別に計算した primal 値を返す。今回の構造的に信頼不可な行ではその値・微分不一致が残る」である。「過去の修正が一切コードにない」とは言えない。

## 再現条件と返り値

経路はネイティブの統一 API `LightCurve(..., with_gradient=True)`、`jax=False`、`finite_source_backend="algebraic_boundary"`。この記録は JAX 変換経路の評価ではない。

```text
t0    = 0
u0    = 1e-9
tE    = 10
alpha = 1.186247434824958
rho   = 0.1671007233467463
q     = 7.886132346228951e-7
s     = 0.710053684596912
LD    = linear(0.5)
tol = reltol = 1e-3
t     = -1.6710172334674631 day
```

光源縁の幾何学的な通過時刻は `-rho*tE = -1.671007233467463 day`。評価時刻はそこから `1e-5 day`（約0.864秒）前で、`u0=1e-9` のほぼ中心通過である。

記録された結果:

```text
magnification = 7.460590973565656
status = 0
value_converged = true
support_certified = true
gradient_valid = false
gradient parameters = (t0, u0, tE, alpha, rho, q, s)
gradient candidate = (-20.4885425984, 0.3469536789, 3.4236707771,
                     -0.05797676255, 161.08606859, 103.00912347,
                     -0.01036820866)
internal grad_error = 23.47241122497
unsafe_reason = "structurally unreliable ForwardJet reconstruction"
```

`grad_error` はカーネル内の二つの ForwardJet 積分再構成の不一致量で、独立な勾配誤差評価ではない。値の診断では `error_estimate=0.00267598`、`finite_source_method=algebraic_boundary`、`stop=converged` だった。

## 原因の根拠

代数境界ヤコビアンは、画像境界上の角度 `theta` を `F(theta)=0` の根として追跡する。勾配には陰関数微分が必要で、かすめ交差では `F_theta` が小さくなり、根の移動量が不安定になる。積分帯の端点では `(F, F_theta)` に対する連立陰関数系を解くため、その行列式が小さい場合も端点微分が悪条件になる。

- `|F_theta| <= 1e-9 * scale` で角度交差を信頼不可にする: [algebraic_boundary_autodiff.cpp](../src/lcbinint/magnification/algebraic_boundary_autodiff.cpp#L186)
- 端点陰関数系の小さいスケーリング済み行列式を信頼不可にする: [同ファイル](../src/lcbinint/magnification/algebraic_boundary_autodiff.cpp#L310)
- 信頼性は構造条件、有限性、K/G 再構成差を合わせて判定する: [同ファイル](../src/lcbinint/magnification/algebraic_boundary_autodiff.cpp#L521)
- `FiniteSourceMagnifier` はこの経路でヤコビアン計算に `grad_tol=inf` を渡す: [finite_source_magnifier.cpp](../src/lcbinint/magnification/finite_source_magnifier.cpp#L7624)。したがってこのケースの `gradient_valid=false` は、有限差分の不一致量が通常の有限閾値を超えたためではなく、構造チェックが落ちたため。
- 計測時の一時的なゲート記録では、この点と近傍の値支持済み点で「grazing angular crossing」と「ill-conditioned band endpoint IFT」の両方が発火した。計測用 instrumentation は確認後に戻し、ソースを再照合してからビルドした。
- カーネルは構造チェックに落ちても、有限な候補があれば `jacobian` に保持する: [algebraic_boundary_autodiff.cpp](../src/lcbinint/magnification/algebraic_boundary_autodiff.cpp#L529)。Python API も候補と `gradient_valid` を分離して返す: [__init__.py](../python/lcbinint/__init__.py#L194)。

以上から「接触だから微分が存在しない」とはまだ言えない。今回の評価時刻は接触点そのものから約0.864秒ずれている。悪条件な境界微分の数値誤差と、接触での真の非微分可能性は、現状の証拠では分離できていない。

## 同じ値エンジンによる有限差分

値のみ API を同じパラメータ点で動かし、ステップ幅を変えた中央差分では次の傾向が得られた。

| パラメータ | 返された候補 | 値のみ API の差分 | 読み取り |
|---|---:|---:|---|
| `t0` | `-20.4885` | `-24.1374`, `-24.1387`（`h=1e-6`, `3e-6`） | 差分は安定し、候補との差が残る |
| `q` | `103.009` | `52.6785`, `52.6779`, `52.6770`（相対ステップ `0.001`, `0.003`, `0.01`） | 候補は差分の約1.96倍 |
| `alpha` | `-0.05798` | `-0.1518`, `-0.1584`, `-0.1615`（`h=0.0001`, `0.0003`, `0.001`） | ステップを狭めると差分はまとまるが候補と合わない |
| `s` | `-0.01037` | `+0.00301`〜`+0.00581` | 微分信号が小さく、差分の安定性は弱い |
| `rho` | `161.086` | 中央差分を確立できず | 摂動した片側で値支持が失われる |

少なくとも `t0`, `q`, `alpha` では、現在返る有限候補を妥当な精度の勾配とみなせない。値支持が切り替わる `rho` の差分は、真の片側極限の検証を要する。

## このケースでの頻度と一般化の限界

同じ固定パラメータ、同じネイティブ経路、`tol=reltol=1e-3` で時刻だけを走査した。

- `[-10, +10] day` の一様201点では、値収束かつ支持認定された点は25点。その25点すべてで `gradient_valid=false`。残り176点は勾配頻度の分母に含めていない。
- 各接触時刻の `±1e-4 day`（±8.64秒）を201点、間隔 `1e-6 day` で走査すると、支持認定点は ingress が122点、egress が115点。その支持認定点はすべて `gradient_valid=false`。

この固定系の時刻範囲では、無効判定は一つの評価時刻に限られない。一方、`u0=1e-9` のほぼ中心通過と光源縁付近を選んだケースであり、全パラメータ空間における発生率は測っていない。現状から「一般入力で何%」とは結論できない。

既存記録も一般的な分母には使えない。

- [12ケース比較の metadata](library_comparison_20261016/corrected_value_gradient_12cases/metadata.json) は `holonomic_gradient` 経路で、今回のネイティブ代数境界ヤコビアンとは別。
- [issue 6/7 API 監査](library_comparison_20261016/issue6_7_gradient_api_audit_20261017/metadata.json) は現行形式の `LightCurve(..., with_gradient=True)` を含むが、4つの選定ケースだけで、実行時 HEAD も `40e66e...`。
- [fused API 監査](library_comparison_20261016/issue6_lcbinint_fused_api_20261017/metadata.json) の `401/401 gradient_valid` は、同時に `support_certified=0`、勾配付き返り値の status が全点 `2`。後続の [status-gated 監査](library_comparison_20261016/issue6_lcbinint_status_gated_gradient_20261017/metadata.json) は値 status が全点失敗、または401点中1点だけ受理だった。いずれも母集団頻度や勾配精度の証明にはならない。

## 次の調査と対応方針

1. **有限候補を保持する API 契約を維持する。** `gradient_valid=false` は信頼性の診断として返し、値や計算済み勾配をゼロや `None` に置換しない。現ブランチの説明もこの契約を記載している。
2. **境界微分の誤差原因を局所化する。** 同じ値エンジンで接触時刻の両側を細かく走査し、各パラメータの中央差分と片側差分を複数ステップで記録する。各摂動について value status と support 認定も保存する。
3. **まず端点ヤコビアンを直す。** 角度根の追跡と `(F, F_theta)` の連立解について、条件数に応じた誤差評価または高精度演算を比較する。閾値を緩めるだけの修正は、候補が有限差分と合わない事実を解決しない。
4. **微分可能性を判定する。** 両側差分が共通値へ収束するか、接触をまたいで異なる片側極限になるかを確認する。後者なら一意な古典勾配として扱わず、API で返す勾配候補の意味を明記する。
5. **発生率は別の実験として測る。** 代表的なパラメータ分布と観測時刻の選び方を定義してから、代数境界経路の値支持点に条件づけた `gradient_valid` 率を集計する。

## 実行 provenance

- ネイティブ経路: checkout 内の `python/lcbinint/__init__.py` と `build-algebraic-boundary/python-api/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so` を明示してロード。
- native extension SHA-256: `bf461df04adac1c8665c7f5329d44bd3dae581c0d0a46b96fd074d8b94898cb4`
- Python wrapper SHA-256: `5f993363edd30660bade44ee59d97604077b41313969605b6091fb9bdaf1bf60`
- 勾配実装 SHA-256: `18b5b13d4adfef5fe1e1f8d1dd66d2ba3c8680645b071b895c31ed1a2530aa9e`
- finite-source caller SHA-256: `4b7b5d41e3cb4536f08cde947dc8341a7db824bed14a78bf337941e457a90224`
- 既存計測記録には `python/bind_lc.cpp` の SHA-256 がない。今回確認した dirty source の SHA-256 は `8844a55bccb74199cb788a093d4ac01bd95f824f50c3b5f497ddd7566f8d3d38`。したがって native extension 全体と binding source の厳密な build 対応は、現存する記録だけでは確定できない。
- この conda 環境では通常の `import lcbinint` が別の site-packages 版に解決された。再計測時は `module.__file__` と native extension の `__file__` を確認し、対象 checkout の wrapper と binary をロードする。
- この文書の作成ではコードや既存 evidence は変更していない。作業ツリーには本件以前から変更・未追跡ファイルが多数あるため、状態を保全する。
