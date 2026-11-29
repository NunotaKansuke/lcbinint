# 境界残差・判別式support prototype

2026-10-12。ブランチ `feature/boundary-error-and-discriminant-support`。
baseline: `b51c00c566667fc2ed1fe640543219f480642002`。未コミットの初期実装。

これは区間版だけを使う初期測定の記録。後続のfilter実装・最新のコスト測定は [discriminant-filter-report.md](discriminant-filter-report.md) を参照。

## 実装した範囲

- binary lensの実五次多項式について、区間演算によるBezout行列の判別式符号から3像・5像を判定する。座標縮約の退化因子も評価する。軸上、符号不確定、非対応の浮動小数点条件では未確定を返す。
- Bennett境界則に対して、境界値と内側2点から `a+b sqrt(t)+c t` を合わせ、モデルの厳密積分と既存境界則との差を求める。`delta_c`の分岐による平方根項の残差も含む。
- `LCBININT_DISCRIMINANT_DIAGNOSTICS=1` で既存support probeのroot solveと像数を照合し、時間・不一致・未確定を記録する。
- `LCBININT_BOUNDARY_DIAGNOSTICS=1` でpolarおよびCartesian run-unionの境界残差を記録する。polarは既存の内部点を再利用し、Cartesianは境界ごとに内部の隣接点を追加評価する。
- Pythonのprivate診断API、unit test、独立buildを使うpilot harnessを追加した。

既定では診断は無効。既存root solve、seed、nbin、受理判断を変更しない。
境界残差のcounterは正規化前のimage-plane flux単位であり、増光率誤差ではない。
one-node runや現在のモデルに対応しないLD・退化条件は未確定として数える。

## 数学的な作用域

判別式の判定には外向きに丸めたbinary64区間を使う。非fast-math、round-to-nearest、gradual underflowを前提とし、検出可能な非対応条件は拒否する。有限集合でのroot照合は全配置の証明ではない。

Bennettモデル残差はそのモデルに対する積分差である。未知の剰余、境界位置誤差、内部積分、外側座標の積分誤差の上限を与えない。現時点では結果の受理に使えない。

像数が同じでも別のsource成分・image成分を網羅したとは限らない。代表probeの選択には連続幾何の成分ごとの根拠が必要であり、連続imageの連結性だけで離散flood fillの到達性を保証できない。

## 検証結果

別build `/tmp/lcbinint-boundary-support-build`、GCC 11.5、Release、Python 3.10.19。既存の `build/` は参照として保持した。

- CTest: `unit_core` と `unit_boundary_support`、2/2成功。
- Bennettおよびfinite-source regression: 6件成功。import先が上記の別buildであることを確認。
- unitの通常配置2,000点: 1,979点で像数を判定、21点未確定、判定できた点のroot照合不一致0。
- caustic近傍を含む直接診断1,700点: 1,651点判定、軸上7点、判別式不確定42点、不一致0。
- timed trajectoryの24反復: 判別式148,824回、判定130,616回、不一致0。
- targetの1,536 epochについて、診断有効・無効の増光率は完全一致。新buildの診断無効値と既存baseline buildの値も完全一致。

rootは独立のcomplex polynomial経路と既存native safety診断で照合した。全配置の高精度参照検証や誤差推定器のcoverage評価は未完了。

## コストと判断

staticの2 trajectory、Cartesian/polar、nbin=16/64、linear LD、各64 epochを3反復。OMP/BLASとも1 thread。同じ幾何・異なるtrajectoryでwarmupし、測定対象のroot処理が実行されたことをcounterで確認した。

native probeの測定範囲では判別式は1.98–2.05 µs/probe、既存root solveは1.52–1.59 µs/probe。外向き丸めの隣接浮動小数点操作を最適化して判別式を初期版から約2倍高速化したが、依然root solveより高い。

診断版はroot solveも実行するため総時間は増加する。この結果から本番の速度向上、nbin削減、精度改善を主張できない。直接Python APIの時間にはdispatchも含まれるため、native kernelの比較には使わない。

## 再現と保存先

```sh
ctest --test-dir /tmp/lcbinint-boundary-support-build --output-on-failure
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tests.diagnostics.recal2026.boundary_support_pilot \
  --build /tmp/lcbinint-boundary-support-build \
  --reference-build /rogue1_8/nunota/lcbinint/build \
  --output /tmp/boundary-support-reproduction
```

正式な今回の出力は `tests/diagnostics/results/recal2026/boundary-support-prototype-20261012-v3/`。
`summary.json`、各modeの全値・counter・時間、log、dirty diff、今回のsource snapshotとhashを保存した。
初回出力は診断API参照ミスによる失敗、v2は最適化前の記録である。いずれも保持し、最終結果にはv3を使う。

## 次の実装に必要なこと

1. 判別式のcaustic因子の直接評価・filtered評価を導出し、厳密判定へのfallback込みでroot solveより安くなるか測る。不確定点を任意のepsilonで3像・5像に振り分けない。
2. Bennett残差と独立のflux誤差を対比し、剰余、外側積分、境界位置の寄与を分離する。局所細分化の優先度として使える作用域を特定する。
3. 成分ごとの代表probeとgrid到達性の条件を導出した後、root solve削減を導入する。
4. 受理条件と局所細分化を実装した後に初期nbinを下げ、独立holdoutで精度・総時間を測る。

局所適応積分、fluxの検証付き上限、caustic全体計算の除去、orbital-motionの速度評価、default昇格は未実施。
