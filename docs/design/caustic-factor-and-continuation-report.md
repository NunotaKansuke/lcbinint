# caustic因子の高速評価と物理像の追跡

日付: 2026-10-12  
ブランチ: `feature/boundary-error-and-discriminant-support`  
baseline: `master@b51c00c566667fc2ed1fe640543219f480642002`  
状態: private環境変数による実験経路。production/default受理は未完了。

## 目的

support probeの完全な複素五次方程式solveを従来の20%以下、可能なら10%以下にする。像数判定・追跡・証明の追加費用を含む総時間も測定する。root数だけ減って総時間が悪化する方式は採用しない。

## caustic因子の評価

保存済みexact identityの1294項を入力に、レンズ配置ごとの81個のsource係数を作り、probeではHorner評価する。`generate_caustic_factor.py`が生成するheaderは入力SHA256を記録する。キャッシュはthread-local、nativeのseparationとmass ratioの完全一致を鍵とし、軌道運動で配置が変わると再計算する。

そのままのCartesian展開はplanetary caustic近傍の桁落ちで遅くなった。そこで

```
x = u + l - 1/l
```

をexact整数演算で代入し、項を丸める前に合算した。1505個のLaurent項（lの次数-8〜16）となる。generatorは逆代入で元の1294項へ厳密に戻ることも確認する。これは近似式への置換ではない。

- 係数と座標変換は丸め誤差を囲む`FilteredBall`で保持する。
- Kの符号が確定しなければ、従来の五次判別式filterとoutward intervalへ戻る。
- K<0で5像、K>0で3像。Kがゼロを含む場合は未確定。
- 軸上・縮約W=0について、Kが非ゼロの領域では像数を連続延長できる。物理causticはK=0に含まれ、regular imageの数はcausticを跨がない近傍で一定だからである。Kの零点はこの延長で受理しない。s=0、q=0や非有限入力は従来どおり拒否する。
- arithmetic環境のチェックを維持する。fast-mathやFTZ等では符号certificateを出さない。

式と符号の背景: [Asada, Kasai & Kasai (2002)](https://arxiv.org/abs/astro-ph/0211390)、Eq. (2.23–24)。全係数の実体は保存済みexact derivation artifact。

## 接続の保証による代表共有

方向/extremumを越えて、同じ像数の近隣代表を探す。source disk内の経路に対し、Kのrectangle評価と線分方向の平均値定理によるenclosureを試す。既に解いた光源中心も再利用する。軸を跨ぐ場合もKが非ゼロなら処理できる。

しかし5配置のpilotでは、完全solveの残りは約45〜100%、総時間は約1.01〜2.34倍だった。probeごとに経路の証明を作る費用が大きい。この方式を速くなったとして採用しない。

## 物理像の追跡

`LCBININT_PROBE_CONTINUATION=1`では各probeの全seedを残し、完全な多項式solveを近隣probeからの物理lens map Newton追跡へ置き換える。

受理条件:

1. 誤差付き判別式でそのprobeの物理像数が確定する。
2. 同じ像数の既存probeから全像を追跡する。
3. 各像の閉じたboxに対し、Krawczyk像がboxの内部へ厳密に入る。
4. `I-CJ`の行和ノルム上限が1未満で、各box内の解が一意。
5. outward intervalで全boxが互いに交わらないことを確認する。
6. この独立な像の個数が判別式の像数に一致する。

これでprobeの像の網羅性を確認する。全source diskの既存support証明や面積積分誤差の保証を置き換えるものではない。Newton proposalと停止閾値は受理保証に使わず、上記の包含・一意性・像数照合が最終判定になる。失敗すると従来の完全solveへ戻る。

lens mapの丸め誤差付き評価はnativeの入力s,qから質量とorigin shiftを再構成し、その係数を配置ごとにキャッシュする。hint seedを光源中心の全像と誤認しない。Krawczyk受理後も全probeで画像位置をseedとして追加するので、代表の削除による離散fillの到達性問題を避けられる。

最初の追跡版で完全solveは約19〜38%に減ったが総時間は1.00〜1.19倍だった。失敗内訳ではKrawczyk包含より、Newton非収束・fold partnerの重複収束が支配的だった。最良版は残差を減らすbacktrackingとparity保持をNewton proposalに追加した。Newtonが丸め誤差で停滞しても、Krawczyk包含・一意性を満たせば受理する。半径は補正の誤差付き上限から選び、上限を超えるとfallbackする。Newton停止条件は証明の代用にしない。

証明ではpointの残差とboxのJacobianを別々に計算し、必要のない項を省く。全く同じprobeの証明済み結果だけは再利用する。未検証のcold root結果をこの再利用に混ぜない。

## 測定と再現

独立Release extension: `/tmp/lcbinint-boundary-support-build`。既存baseline extensionは上書きしていない。ソフトウェアtest suiteは実行せず、既存numerical pilotで値・像数・仕事量・時間を測った。

5配置: `(s,q)=(1.3,1e-4),(1.1,1e-5),(0.6,0.3),(1,1),(2,0.1)`。Cartesian/polar、nbin16/64、各3repeat×64 epoch、合計3840 target epoch/mode。caustic cacheは別trajectoryでwarm、target trajectoryのresult cacheはwarmしない。polarはbaseline/candidate双方でseed非依存geometry gridを使う。線形LD係数0.5。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tests.diagnostics.recal2026.boundary_support_pilot \
  --build /tmp/lcbinint-boundary-support-build \
  --caustic-factor --verified-links --continuation \
  --topology-matrix --polar-geometry-grid \
  --output tests/diagnostics/results/recal2026/probe-continuation-20261012-v5
```

`verified`というworker名はharnessの既存名。このコマンドでは代表削除の環境変数を設定せず、像追跡だけを有効にする。

各結果directoryには実際のextensionのSHA256、環境、全値、repeat別counter、source snapshot/manifestがある。

保存結果:

- `caustic-factor-cache-20261012-v1`: 無移動の展開は約2µsへ悪化。
- `caustic-factor-cache-20261012-v2`: exact座標移動でplanetary判定は約0.45〜0.47µs。
- `caustic-factor-cache-20261012-v3/v4`: 5配置へ拡張、経路共有は総時間の改善なし。
- `probe-continuation-20261012-v1/v2`: 初期追跡と係数キャッシュ版。増光率はbaselineと全件一致、像数mismatchゼロ。

## 最良版の結果

`probe-continuation-20261012-v5/performance-table.json`に機械可読の集計を保存した。root残存率と時間比は各配置のCartesian/polar、nbin16/64のrepeat中央値に対する範囲。

| s | q | 完全probe solve残存率 | candidate / baseline時間 | 像数判定費用 |
|---|---|---|---|---|
| 1.3 | 1e-4 | 12.1〜12.8% | 1.007〜1.120 | 0.429〜0.437 µs |
| 1.1 | 1e-5 | 13.4〜14.1% | 1.001〜1.067 | 0.432〜0.447 µs |
| 0.6 | 0.3 | 22.3% | 1.027〜1.107 | 0.719〜0.735 µs |
| 1.0 | 1.0 | 20.4〜20.5% | 1.043〜1.100 | 0.437〜0.439 µs |
| 2.0 | 0.1 | 12.0〜12.6% | 1.016〜1.089 | 0.430〜0.431 µs |

全repeatの完全probe solve合計は **229,072 → 33,684、残り14.70%**。全体集計では20%目標を満たすが、2配置はまだ20%を上回り、10%以下は未達。3840 target epochの増光率はbaselineと完全一致、shadow/direct像数mismatchはゼロだった。

判別式は以前の約1.0 µsから、多くの配置で約0.43 µsへ短縮できた。ただし有限光源の総時間は今回の中央値で0.1〜12%悪化しており、総時間の高速化は未達。証明を含む追跡の費用は約1.59〜2.31 µs/probeで、従来の完全solve約1.5 µsより高い。root数の削減を総時間の改善と扱わない。

追加の逆Jacobian予測と分母共有版（v6）は総時間がさらに悪化した。コードをv5へ戻して再buildし、v5のnative source全項と現在のファイルが一致し、native extensionのSHA256も測定時と一致することを確認した。v6のsourceと結果は保存してある。現在のnativeコードは最良測定版に対応する。最後にexact formula JSONを`recal2026/caustic_factor_exact.json`へ同梱し、offline generatorをそのファイルへ向けた。harnessのsnapshot対象にも加えた。生成headerの内容、native source、extension hashは変わっていない。測定後のpackaging変更は`PACKAGING_NOTE.md`、`final-source-snapshot`と`final-source-manifest.json`へ記録し、測定時のsnapshotは保存してある。

次に効きそうなのは、probeごとに作る一意性certificateの再利用と、安い解析的なJacobian変動上限による受理判定。単なるNewton残差閾値の緩和や未保証のcount-only pruningへは戻さない。軌道運動と短いcrossing/grazing/cuspを含む独立holdoutへ進む前に、総時間が改善する構成を選ぶ。

## 残る制限

- root counterはsupport probeの完全多項式solve要求数。内部のwarm-polish後のcold retryを別々に数えたkernel呼び出し総数ではない。光源中心等の他のsolveやNewton反復をゼロ扱いした総計ではない。
- 速度比はwarmな静的caustic cacheを使う有限光源の計算時間。軌道運動で係数cacheが毎epoch失効する費用は別途測る必要がある。
- baselineとの値一致は独立な真値に対する積分誤差保証ではない。
- 5配置は専用の短いcrossing/grazing/cusp holdoutを代替しない。
- nbin law、Bennettパラメータ、公開APIとdefault経路はこの測定で変更していない。
- 時間が悪化する経路をdefaultへ統合しない。全誤差上限、source support網羅性、離散gridの検証は引き続き必要。
