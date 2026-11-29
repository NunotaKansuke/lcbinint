# caustic情報による代表probeの接続判定

2026-10-12、`feature/boundary-error-and-discriminant-support`。
baseline `b51c00c566667fc2ed1fe640543219f480642002`、未コミット。

## 実装した経路

`CausticProbeLinks` は、既存のcaustic polylineの各辺を、隣接点の二階差分から得るmarginで膨らませたboxとして保持する。32辺単位のcoarse boxで遠方を除外し、probe間の線分が各boxから分離しているか外向き区間で判定する。
物理的なcausticの包含をこのmarginだけで保証しない。現在の二階差分には、連続曲線の補間剰余を包む導出・区間データがない。

各extremum・方向について最後に完全に解いたprobeを代表とする。接続判定が不確定なら、そのprobeを完全に解いて新しい代表にする。像数の変化だけで成分を区別せず、線分の幾何情報も使う。
両endpointが光源disk内部にあることを区間演算で確認する。diskの凸性からその線分もdisk内部にある。

- `LCBININT_REPRESENTATIVE_PROBES=polyline-links`: sampled causticに対する接続候補と、endpointの判別式countの一致を使う条件付き診断。true causticに対する網羅性のcertificateではない。
- `LCBININT_REPRESENTATIVE_PROBES=verified-links`: 同じ候補に対し、線分全体の五次判別式・座標退化因子の区間評価を追加する。深さ2まで、最大7 boxで符号を確認できた場合だけrootを省く。それ以外は完全rootへ戻す。

線分は `a+t*(b-a)` として、tのdyadicな区間から毎回enclosureを作る。丸めた中点座標で線分を折り曲げる分割をしない。
localな接続の確認は、既存support descriptor全体の網羅性、代表root solverの正確性、離散gridの到達性、flux誤差の保証とは別である。

## 5配置の測定

既存2配置にclose/resonant/wideの3配置を追加した。

| s | q | rho / 最大caustic branchのextent |
| --- | --- | --- |
| 1.3 | 1e-4 | 1.0 |
| 1.1 | 1e-5 | 0.3 |
| 0.6 | 0.3 | 0.25 |
| 1.0 | 1.0 | 0.3 |
| 2.0 | 0.1 | 0.25 |

各配置でCartesian/polar、nbin=16/64、64 epoch、3反復、linear LD、OMP/BLAS各1 thread。計3,840 target epoch/mode。
polarは前段階のseed非依存geometry-gridを用いる。traceなしで測定し、異なるtrajectoryでwarmupした。
これは5 trajectory周辺の小さいpilotであり、短いcrossing・接線接触を個別に分離したholdout campaignではない。

| 経路 | 完全root総数 | 省略総数 | baselineからの値の差 | 総時間比の範囲 |
| --- | --- | --- | --- | --- |
| baseline | 229,072 | 0 | — | 1 |
| polyline-links | 98,168 | 130,904 | Cartesian最大4.16e-16相対、polar完全一致 | 約1.00–1.36 |
| verified-links | 229,072 | 0 | 全値完全一致 | 約1.01–1.99 |

root総数は全反復のcounter合計、総時間比はworkloadごとのmedian反復。条件付き版は約57%のrootを省いたが、幾何判定とindex生成の費用が増えて総時間の利益を示せなかった。
両版とも179,904回の接続候補を調べ、148,012回がsampled polylineに対してclearだった。厳密版は444,036回のbox評価を行ったが、全候補が不確定でroot省略0だった。
この不確定は「すべてにcrossingがある」という証拠ではない。元の行列式を区間消去する評価の広がりが実用上の障害になっている。

shadowの像数照合不一致0、shadow/baselineの値は完全一致。正式pilotのsource manifestと測定後sourceのhash一致を確認した。
真のflux誤差の独立参照は計算していない。値一致だけで網羅性・精度を受理しない。
defaultのseed、格子、nbin、tolerance受理は変更していない。

## caustic因子の厳密な記号導出

[Asada・Kasai・Kasai (2002)](https://arxiv.org/abs/astro-ph/0211390) のEq. (2.23)は、五次判別式を座標縮約因子とcaustic因子Kに分ける。Eq. (2.24)のsource次数は16で、論文には先頭2係数のみが明記されている。

既存の実五次式の係数から、有理数の多変数多項式ringでBezout行列を構成し、Bareiss消去とexact divisionでKを取り出した。

```
W = y^2 * w
det Bezout(p,p') = leading(p)^2 * discriminant(p)
                 = -4*l^4*nu^4*y^12*w^2*K
```

初版は45秒の制限で停止した。次版では既知のleading/y因子を行列のrow/columnから先に除き、定数pivotを先頭に置くことで35.2秒で完了した。
exact division後の再構成が恒等的に一致することと、論文に明記されたsource次数16・15の項の一致を確認した。数値fitではない。

得られたKは4変数(l,nu,x,y)の1,294項。xとyだけで整理すると81係数で、yの奇数べきはない。
この式はまだnative runtimeへ導入していない。因子を除いた後も、浮動小数点の相殺・source区間の依存性を包む実装と費用評価が必要。

## 再現・保存

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tests.diagnostics.recal2026.boundary_support_pilot \
  --build /tmp/lcbinint-boundary-support-build --polyline-links --verified-links \
  --topology-matrix --polar-geometry-grid --output /tmp/caustic-links-reproduction
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 45s python -m tests.diagnostics.recal2026.derive_caustic_factor \
  --strip-known-factors --output /tmp/caustic-factor-reproduction
```

`tests/diagnostics/results/recal2026/caustic-probe-links-20261012-v1/` に全値・counter・時間・source snapshotとhashを保存。
`caustic-factor-derivation-20261012-v1/` にtimeout状態と実行source、`caustic-factor-derivation-20261012-v2/` に正確な全項、導出source・hash・command・log・恒等式確認のprovenanceを保存した。
software test suiteは追加・実行していない。独立build、既存数値pilot、exact algebraの結果を記録する。

## 次の実作業

厳密版の全件fallbackと条件付き版の速度悪化を受理して、現在のpolyline/indexと区間行列式を本番へ昇格しない。
次はKをgeometry係数とsource評価に分け、source線分を同じパラメータで評価する構成を実装する。係数のHorner/区間・Taylor/Bernsteinなど、相殺と依存性をどこまで抑えられるかを小さい集合で測る。
polylineは探索候補を減らす用途に限定し、true causticの不在の根拠をKの符号評価に置く。
短いcrossing・cusp・grazingの専用holdout、離散fillのseed網羅性、独立flux精度、orbital motionの総時間は引き続き未完了。
