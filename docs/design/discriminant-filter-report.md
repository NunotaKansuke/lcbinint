# 判別式の丸め誤差filter

2026-10-12。`feature/boundary-error-and-discriminant-support` の次段階。
baselineは `master@b51c00c566667fc2ed1fe640543219f480642002`、変更は未コミット。

## 変更

`FilteredBall` は中心値 `v` と誤差半径 `r` で真値を包含する。座標変換、質量の正規化、五次多項式の係数、Bezout行列、消去計算まで同じ型で評価する。
`|v| > r` のpivotだけで行列式の符号が決まる場合に像数を返す。
退化因子の符号・行列式が不確定なら、前段階の外向き丸め区間版を実行する。
filterで解決した回数を `discriminant_filtered` counterに追加した。

private Python APIの `interval_only=True` でfilterを通らず区間版を実行できる。
観測用support経路は引き続き全probeを完全に解く。像数判定をseed省略・support受理に使う変更は含まない。

## 誤差伝播の根拠と前提

binary64、round-to-nearest、gradual underflow、fast-math無効が前提。検出した非対応条件は拒否する。
`eps=2^-52`、`eta=2^-1074` とする。基本演算の中心値に対する丸め誤差は、正常な有限演算について `eps*|v|+eta` で保守的に包める。
非負の半径計算自身の丸めを包むため、実装の各短い式に
`U(z)=fl(fl(z*(1+16*eps))+16*eta)` を適用する。式中の演算数より十分大きい係数を用い、途中のunderflowも加算項で包む。

入力の包含を `A=a±ra`、`B=b±rb` とすると、中心値の丸めを除く基本上限は次の通り。

- 加算: `ra+rb`。
- 乗算: `|a|*rb+|b|*ra+ra*rb`。
- 除算: `v=fl(a/b)`、中心除算の丸め上限 `e`、正の下限 `L <= |b|-rb` に対して、`(ra+|v|*rb+e*|b|)/L`。

除算では分子の半径計算を先に `U` で包んでから `L` で割る。最後にだけ丸め余裕を足すと、分子のunderflow誤差が小さい分母で増幅される場合を包めない。
`L` は差の丸め余裕を引いて構成し、非正ならfilterを拒否する。
overflow・NaN・非有限半径は符号判定を拒否する。

このfilterは有限集合への経験的epsilonではなく、演算誤差の伝播に基づく。ただし数学モデルの座標・判別式と物理像数の関係、非対応compiler/実行環境までの全面的監査を、今回の有限pilotの一致だけで証明したとは扱わない。
積分fluxやsupport全体の誤差保証とは別である。

## 測定条件と保存先

前段階と同じ2 trajectory、Cartesian/polar、nbin=16/64、linear LD、64 epoch、各3反復、OMP/BLAS各1 thread。
結果cacheを温めない別trajectoryのwarmupを使用する。native counterの時間でrootと判別式を比較する。
直接診断ではcaustic近傍を含む1,700点を、root経路および区間版と照合する。

build: `/tmp/lcbinint-boundary-support-build`、GCC 11.5、Release。

```sh
cmake --build /tmp/lcbinint-boundary-support-build -j 2
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tests.diagnostics.recal2026.boundary_support_pilot \
  --build /tmp/lcbinint-boundary-support-build \
  --reference-build /rogue1_8/nunota/lcbinint/build \
  --output /tmp/discriminant-filter-reproduction
```

最終測定の保存先は `tests/diagnostics/results/recal2026/boundary-support-filtered-20261012-v2/`。
v1は探索用binaryを測定中にsourceを修正したため、source snapshotとbinaryが一致しない。`PROVENANCE_NOTE.md` に記録し、最終根拠から除外する。

今回software test suiteは追加・実行していない。buildと既存の数値pilotによる測定を行った。前段階のunit/regression成功を今回の変更の検証結果として数え直さない。

## 最終測定結果

| s, q | grid | nbin | 判別式 µs/probe | 完全root µs/probe |
| --- | --- | --- | --- | --- |
| 1.3, 1e-4 | Cartesian | 16 | 1.038 | 1.549 |
| 1.3, 1e-4 | Cartesian | 64 | 1.055 | 1.586 |
| 1.3, 1e-4 | polar | 16 | 1.065 | 1.596 |
| 1.3, 1e-4 | polar | 64 | 1.051 | 1.578 |
| 1.1, 1e-5 | Cartesian | 16 | 1.064 | 1.504 |
| 1.1, 1e-5 | Cartesian | 64 | 1.072 | 1.512 |
| 1.1, 1e-5 | polar | 16 | 1.109 | 1.560 |
| 1.1, 1e-5 | polar | 64 | 1.111 | 1.533 |

各セルは総時間で選んだmedian反復のnative counter。判別式の時間はfilter失敗時の区間版fallbackも含む。
同じ反復内でrootより約28–33%安い。前段階の区間版だけの約1.98–2.05 µsに対して約半分だが、前段階とは別runの比較である。

- timed probe総数148,824。filterで130,476点、区間fallbackを含め130,616点を判定。不一致0。
- 直接診断1,700点。filterで1,650点、区間fallbackでさらに1点を判定。判定できた1,651点すべてでrootおよび区間版との像数一致。
- target 1,536 epochで診断有効・無効の増光率が完全一致。新buildの診断無効値と既存baseline buildも完全一致。
- 最終出力のsource manifestと測定後のsourceのhash一致を確認した。

ここで示した利益は像数判定1回の費用だけである。診断経路はrootも計算するため、light curve全体は高速化していない。seed省略・nbin削減の効果をこの値から報告しない。

## 未完了

像数判定のコスト低減は代表seed選択の前提の一つ。完全root solveを省くには、source内成分ごとの像位置seedと離散grid到達性を確保する必要がある。
nbin・境界の局所適応積分・誤差受理・orbital caustic省略は変更していない。
