# critical curveの再利用によるseed削減と局所fallback

後続のcritical root追跡・連続phase enclosureの実装と限定測定は
[critical-continuation-and-phase-enclosure-report.md](critical-continuation-and-phase-enclosure-report.md)
を参照。下記はseed削減段階の当時の測定と受理範囲を保持している。

## 結果

2026-10-12、`feature/boundary-error-and-discriminant-support`、派生元
`master@b51c00c566667fc2ed1fe640543219f480642002` のdirty sourceで測定した。

- support probeの完全root求解要求: **229,072 → 4,708、残存2.06%**。
- 各workloadの3repeatをまとめた残存率は最大約18%。中央値の試行では最大約18.2%。
- 総kernel時間: Cartesianの合計で**14.3%短縮**、polarで**3.0%短縮**。
  全20 workloadの中央値時間の合計では**4.5%短縮**。
- 個別workload: Cartesian **3.5–45.0%短縮**、polar **1.7–12.9%短縮**。
- 3,840 target epochの増光率差は最大相対 **4.16e-16**。
  geometry guardを入れる前の旧baselineとも、このpilotでは丸め誤差内で一致した。

これは静的geometryでcaustic cacheをwarmupした限定pilotである。
連続critical curveの網羅性、任意の格子での到達性、面積誤差上限、orbital motionの
総時間は未受理。**実験用経路であり、標準には昇格していない。**

## 設計を変えた理由

Cartesianの標準経路は既にparity-freeのdeterministic multi-run fillである。
旧walkerのparity制限を現在のseed削減の障害として扱った説明は誤りだった。
今回削る対象は、fill改造前から残っていた全probeの完全求解である。

各probeの全像をNewtonで追跡し、各像をKrawczykで証明すると、証明費用が
完全root求解を上回った。source-planeの接続判定を群で共有する方式も、
enclosureの過大評価と準備費用で総時間を改善しなかった。

一方、caustic cacheを作る際には既にimage-planeのcritical curveを求めている。
従来はcausticへ写した後に像位置を捨てていた。これを同じgeometry cacheに残し、
追加のquintic求解なしに像成分のseedとして再利用する。

## 連続系での網羅性の論拠

正の質量を持つbinary lens map `f` と、光源内部の開円盤 `D` を考える。
像成分 `C` は `f^-1(D)` の連結成分とする。

1. `f` は無限遠とレンズのpole近傍で無限遠へ写る。従って、光源内のcompactな
   集合の逆像はcompactであり、`f` はこの領域でproperである。
2. `C` にcritical pointがなければ、`f|C` はlocal diffeomorphismである。
   その像は `D` の中で開かつ閉となるので、連結な `D` 全体を覆う。
3. 従って、その成分は光源中心の像を含む。中心像を含まない成分は必ず
   `C` 内にcritical pointを含む。
4. 中心像と、`critical curve ∩ f^-1(D)` の各連結区間にseedを一つずつ置けば、
   連続系では全像成分へ到達する。同じ像成分に複数のcritical区間が属する場合は
   seedが重複するが、fillのregistryが重複を処理する。

この論拠はsource-planeの全probeを互いにつなぐ証明を要求しない。
ただし、**離散critical samplesが連続区間を漏らしていないことは別の証明**である。
既存のpolylineのsecond differenceはheuristicなsagitta尺度であり、連続curveの
validated interpolation boundとしては扱わない。対応するコードコメントも訂正した。

## 実装と、計算を引き継ぐfallback

- critical curveとcausticを同じcacheに保存し、branchとvertexの対応を保持する。
  `DiskExtremum`にはその対応元を記録する。
- 光源内へ写るsampleの連続区間ごとに、最も光源内部へ深く写るsampleを選ぶ。
  選んだ像位置のlens mapをBallで囲み、光源内部であると確定したseedを追加する。
- seedでカバーしたsample区間に対応するextremumでは、probeの像数だけを
  cheap caustic-factor filterで判定する。確定したprobeは完全求解しない。
- 像数が未確定なら**そのprobeだけ**完全に解き、得た像位置を既存seed集合に追加する。
  同じsource位置を既に解いていれば、その像数と既存seedを再利用する。
- sample区間で確認できないextremumでは、その局所probe列だけ追加求解する。
  他の区間のseed・求解結果・support traversalを捨てない。
- centre-image metadataがないhintから始まった場合には、必要な中心像だけを追加求解し、
  hintを保持してcritical-arc経路を続ける。今回のpilotではこの追加中心求解は0回だった。

現在のcount-uncertain fallbackは、一般のquintic solverが返す完全な像集合を用いる。
既知の像を除いたpolynomialのdeflationは行っていない。
**epoch全体や全supportを従来の処理でやり直すfallbackは導入していない。**

### 格子上の追加探索

`cartesian_run_fill.hpp`に任意のcoverage候補を受け取る追加段階を実装した。
通常のfrontierを終えた後でregistryを確認し、未到達のinside cellだけから追加fillを
始める。既存run、cell weight、component graph、frontierを保持する。
outsideの候補は8近傍だけを調べる。

`LCBININT_CRITICAL_GRID_REPAIR=1`でcritical samplesをこの段階へ渡せる。
今回のpilotでは追加成分は0だった。全sampleを走査する費用だけが増えたため、
最終の速度測定ではこの追加探索を有効にしていない。
連続像が格子で切れる配置を検出したときに局所的に使うための機構として保持する。

## seed数に依存していたBennett補正の修正

初期のcritical-seed結果はCartesianの一部で最大約7.7e-4変わった。
原因を成分欠落と断定してcritical-grid repairを試したが、追加成分は見つからなかった。

具体例 `s=2, q=.1, nbin=16` の同一epochでは、両側ともcoarse cell数4,401、
run数237、最終成分数2、fine-grid評価数1,349で一致した。
旧seedでは192 startsから126 provisional componentsを作り、critical seedでは
8 startsから8 provisional componentsを作った。

Eq. (15)には `provisional_components > 8` というguardが残っていた。
これによって旧seedでは補正が0回、新seedでは1回適用された。
**同じ像形状でも、seed数の変更によって積分則が変わっていた。**

実験用geometry guardは、runの実際の分岐・合流でclean arcを判定する。
さらに、caustic交差を確認した光源ではEq. (15)を新たに受理しない。
最初にclean-arc判定だけを使った版は一部の16binで改善した一方、64binの
独立reference誤差が増えたため、この交差域の受理を見送った。
Eq. (11–14)と既存の局所component refinementは維持する。

`critical-seeds`はこのgeometry guardを自動的に用いる。
比較側にも同じguardを指定し、seed削減と補正の変更を混同しないように測定した。
旧標準guardと比較した増光率も保存して確認した。

## 保証で残る課題と次の具体的な条件

sampled critical arcの連続的な網羅性を確定する必要がある。
その候補はcritical equation

`S(z) = m1/(z-a)^2 + m2/z^2 = w, |w|=1`

に対する局所Rouché enclosureである。像位置proposal `z0` の周囲のpoleを含まない
半径 `r` のdiskで、

`residual + phase_range + H*r^2/2 < A*r`

を確定する。`A`は`|S'(z0)|`の下限、`H`はdisk内の`|S''|`の上限である。
この条件が成立すれば、そのphase区間のcritical rootをdiskに一意に囲める。
そのdiskのlens map enclosureで光源内・外を分類し、未確定なphase区間だけ細分化する。
phase nodeのunit-circle上での順序と全周の被覆、隣接root enclosureの対応も検証する。

これは今後実装・検証する十分条件であり、今回のコードで完成した証明ではない。
`S'`が小さいtopology transitionは局所的に未確定として扱い、既に証明した区間を
残して追加計算する。全像Krawczykを全probeで繰り返す設計には戻さない。

連続critical arcの網羅性と、格子での到達性と、面積積分の誤差保証をそれぞれ受理する。
今回の速度とbaseline一致だけでこれらを受理しない。

## 測定の再現と成果物

Release/GCC 11.5、Python 3.10、OMP/BLAS 1 thread。
5 geometry × Cartesian/polar × nbin 16/64 × 3 repeat × 64 epoch。
同じgeometry・別のsource trajectoryでwarmupし、targetのseed/result cacheを避けた。
両側でseed非依存polar geometry gridとgeometry outer guardを用いた。
公開tolerance法則、nbin、`polar_grid_ratio=4`、`delta_c=.15`は変更していない。
時間の合計はworkloadごとの中央値を足した値である。

```sh
TMPDIR=/rogue1_8/nunota/lcbinint/build-boundary-support/scratch \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/home/nunota/.miniconda3/envs/myenv/bin/python \
  -m tests.diagnostics.recal2026.boundary_support_pilot \
  --build /rogue1_8/nunota/lcbinint/build-boundary-support \
  --caustic-factor --critical-seeds --topology-matrix \
  --polar-geometry-grid --geometry-outer-guard \
  --output NEW_OUTPUT_DIRECTORY
```

- 最終測定: `tests/diagnostics/results/recal2026/critical-seeds-20261012-v6/`
  の`performance-table.json`、mode JSON、source snapshot、manifest。
- `critical-seeds-20261012-v3/boundary-*.log`: seed開始数と補正の因果を切り分けたログ。
- 独立VBMicrolensing reference: `critical-seed-reference-20261012-v2/`。
  旧seed-sensitive epochを選んだ10点で、座標frameをpoint magnificationでも検証する。
  tolerance 1e-7/1e-8のreference間の差も保存する。選択した点の一致をpopulation保証にしない。
- arithmetic audit: `source-box-algebra-20261012-v3/`。
  確定537 boxの4,833点で100桁の元の厳密Kと独立point-image solverを比較する。
  sampled consistencyの確認であり、全box・連続curveの保証を置き換えない。
- 不採用の費用測定: `ray-polynomial-20261012-v1/`、`source-boxes-20261012-v1/`。
  証明が重い方式は標準に採用しない。

最終source packageのcommentとsnapshot listを整えた後、native extension SHA256が
測定時と同じことを確認した。`PACKAGING_NOTE.md`と`final-source-manifest.json`に記録する。
新しいbuildとcompiler scratchはproject側のXFS (`/dev/sdb2`) に置いた。
既存の`/tmp`成果物は履歴として保持し、新たな作業成果物はそこへ置いていない。
