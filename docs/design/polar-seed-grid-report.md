# polarのseed省略と角度格子の切り分け

2026-10-12、`feature/boundary-error-and-discriminant-support`。
baseline `b51c00c566667fc2ed1fe640543219f480642002`、未コミット。

## 観測と介入

前段階のcount-only ablationでpolarの値が最大約0.254%変わった。コードを調べると、`max_image_radius=max(1,max_seed(|z|+4*rho))` を使って `phi_bins=ceil(2*pi*max_image_radius/(dr*polar_grid_ratio))` を決めていた。
seed集合の省略は、fillの起点だけでなく角度格子も変更する。

`LCBININT_POLAR_SEED_TRACE=1` で、source、nbin、seed数、角度格子、inside cell数、cell集合の順序によらない64-bit fingerprint、radial fluxとouter補正後fluxを記録する経路を追加した。
fingerprintの一致だけを数学的なcell集合一致の証明に使わない。
`LCBININT_POLAR_GRID_RADIUS` は格子変更とseed省略を独立に操作する診断用overrideである。

前段階と同じ2 trajectory、polarのnbin=16/64、3反復、各64 target epoch、計768 target epochを比較した。別の64 epochでwarmupし、trace解析ではwarmupを除外する。

### 元の格子

- 367/768 epochでphi_binsが変わり、その367 epochすべてで増光率が変化。
- 同じ格子の401 epochでは増光率が完全一致。inside cell数・fingerprintにも差を検出しなかった。
- 全targetでBennett outer correctionは無効だった。今回はouter補正の切り替えを原因にしない。
- 最大差のepochはnbin=16、source=(-0.5143710188701087, 3.3908906963311155e-19)、rho=0.03710788604836357。baselineは509 seeds、phi_bins=1514、A=2.280423414848237。ablationは236 seeds、phi_bins=1512、A=2.274625004985999。

### 固定格子での介入

同じ診断用radius=1.6を両経路に与えると、768/768 epochでphi_bins、inside cell数、fingerprint、増光率が一致した。
このradiusは原因切り分けのための値であり、精度・最小解像度・全像領域の保証を与えるものではない。radial walkをこの半径で切り落とす処理はない。

この集合では、前段階の差を角度格子の変更で説明できる。成分欠落やseed順序によるfillの変化が支配的という前段階の仮説は、今回の介入結果には支持されない。
任意の配置でのseed網羅性をこの結果で証明したとは扱わない。

## seed非依存のbinary格子

`LCBININT_POLAR_GEOMETRY_GRID=1` の実験経路を追加した。binary mapperのsource-origin shiftを戻した光源diskから `B=max_disk |w|` の上限、lens位置の最大半径 `L`、総mass `M` を求める。

像半径をRとする。R>Lならlens equationと三角不等式から `R <= B + M/(R-L)`。
RがBまたはL以下なら自明な上限に含まれるので、全像について

```
R <= (B + L + sqrt((B-L)^2 + 4M))/2
```

が成立する。source norm、mass和、平方根を含む評価を外向き区間で包み、その上限に既存の4*rho paddingを足して角度格子を決める。
binary64の通常の丸め・gradual underflow・非fast-math、平方根の通常のIEEE丸めを前提とする。非有限の上限は計算結果を拒否する。
この上限は理想的なlens mapの像半径についてのものであり、flux誤差、roundoffを含む全lens-map評価、source成分網羅性のcertificateではない。

root solveやseed集合を上限計算に使わない。tripleの既定経路は変更しない。角度bin数のceil・整数範囲の全面監査は今回の通常入力pilotの範囲外。

### geometry-gridの結果

- 全768 polar target epochで、全probeのroot solveとcount-only ablationの増光率が完全一致。
- phi_bins、inside cell数、fingerprintも全epoch一致。
- 代表化によるroot削減は引き続き約6割。modeのmedian反復ではs=1.3で5,277–5,378回、s=1.1で2,245–2,247回の完全rootを省略した。
- 同じsourceの元baselineのseed半径とgeometry上限を比べ、geometry上限は全targetで上回った。差の範囲は約2.82e-5–4.52e-3。この一致は上限の導出の代わりではない。
- geometry-grid内の診断有効・無効の増光率は完全一致。直接判別式とtimed probeのroot数照合に不一致なし。
- 正式geometry-grid出力のsource manifestと測定後sourceのhash一致を確認した。

角度格子を変更するので、元baselineとgeometry-gridの値が完全一致することは要求しない。これは格子を同一にした上でseed省略の効果を分離する比較であり、fluxの真の誤差を評価したものではない。

## 再現とprovenance

別build `/tmp/lcbinint-boundary-support-build`、GCC 11.5 Release、OMP/BLAS各1 thread。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tests.diagnostics.recal2026.boundary_support_pilot \
  --build /tmp/lcbinint-boundary-support-build --count-ablation --polar-trace \
  --polar-geometry-grid --output /tmp/polar-geometry-reproduction
python -m tests.diagnostics.recal2026.polar_seed_trace_analysis /tmp/polar-geometry-reproduction
```

`tests/diagnostics/results/recal2026/` 内の保存先:

- `polar-seed-diagnosis-20261012-original`: 元の格子。既存baseline buildとの値一致も確認。
- `polar-seed-diagnosis-20261012-fixed-grid`: radius=1.6の介入。旧buildはこのoverrideを持たないため、旧buildとの精度比較として扱わない。
- `polar-seed-diagnosis-20261012-geometry-grid`: seed非依存格子。

全値、counter、trace log、dirty source snapshotとhash、trace解析sourceとhashを保存する。
trace出力を含む時間は純粋な本番時間ではない。これらの時間から速度改善を主張しない。
software test suiteは追加・実行せず、独立buildと既存数値pilotで研究上の比較を行った。

## 受理と残る仕事

元のgridを持つ既定値と、新しいgeometry-gridの値は同じ精度の独立参照ではない。新gridの精度・経験式coverageは別に評価する必要がある。
count-only ablationの代表選択は引き続き未保証。今回は格子による混同を取り除く実装であり、seed網羅性の保証を完成させるものではない。
defaultの格子、seed、nbin則、tolerance受理条件は変更していない。
