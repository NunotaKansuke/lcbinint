# binary / triple：積分と微分の広域チェック

> **後続監査による訂正**：binaryの通常ルート判定に、主レンズ原点の座標を重心原点へ変換せず渡していた。
> 訂正するとbinaryは86条件だけでなく128条件すべてが積分対象となる。除外した42条件も積分対象だった。
> 以下の旧測定値自体は保存するが、binary全体の代表値としては使用しない。
> また、大きな費用は微分の局所演算だけではなく、幾何探索と既存値メッシュ上での追加積分を含む。
> 原点を揃えた公開API照合、過去実装との比較、内訳、訂正後の全128条件は
> `../binary_cost_audit/REPORT.md` を参照。

## 結果

自然に積分へ進む46個の光源円盤、182条件を直接積分器で測定した。
tripleの標準微分経路は一様光源なら中央値で追加15–24%、LDでは35–55%。
今回のfirst-order Fejér経路は標準微分経路より中央値で10–26%遅い。
binaryの接触付近は今回も微分の追加費用が大きく、惑星質量比では約130 msに達する。
ただしbinary/tripleの準備範囲は異なるため、両者の絶対時間の直接比較はしない。

値のSinglePoly・MultiPolyとの差は全460個の「経路×条件」で要求相対誤差内。
これは実装間の一致の検査であり、どちらかを絶対的な真値とする検査ではない。
binaryのLD 2条件では未収束、tripleの惑星系LD 1点では微分の有限差分検査に不一致が残った。
VBMにもNoPolyの異常終了とLDでの方式間不一致があり、全件合格とは扱わない。

## 入力と計測

- binary：共鳴 `(q,s)=(.25,1)`、close `(1,.65)`、wide `(.1,1.6)`、惑星系 `(.001,1.2)`。
- triple：質量比率 `(.72,.2,.08)`、`(.695,.21,.095)`、`(.985,.01,.005)` の3配置。
  レンズ座標は `inputs.json` に固定して保存した。
- 各配置でcritical curveの位相 `.12,1.7` の右端像を光源面へ写像し、局所法線に
  `.4 rho,1.02 rho` ずらした中心を作成。`rho=.015,.15`。
  位相だけからカスプ／foldを厳密分類した試験ではない。
- 一様 `u=0` と線形LD `u=.5`、相対誤差 `1e-3,1e-4`、絶対誤差0。
- 56円盤・224候補条件を通常のルーターで判定。binaryのpoint/hex 42条件を除外し、
  binary 22円盤86条件、triple 24円盤96条件を積分器で直接測定した。
- CPU0固定、thread CPU time、3回warmup後10回。経路の呼出順を回転・反転。
  コンパイルや検証計算と速度計測は重ねていない。
- binaryは両経路に同じ完全な物理像seedと厳密な準備済みsupportを渡し、その構築は計時外。
  tripleは両経路ともsupport準備を計時に含める。状態は条件・経路ごとに独立。
- `mode=0`: 値のみ、`mode=1`: 標準微分、triple `mode=2`: 実験用first-order Fejér微分。
  実行時の微分誤差によるメッシュ制御は使用しない。
- 値のみと微分ありは異なる積分スケジュールなので、微分ありが速い点があること自体は
  キャッシュの使い回しや計測の誤りを示さない。各経路の値・フラグ・仕事量を別々に保存した。

## 速度

以下は各点で `微分あり時間 / 値のみ時間` を求めた後の中央値。
未収束のbinary LD 2条件はこの表の統計から除いたが、生の計測結果は残した。

| 系 | 相対誤差 | 一様 | LD |
|---|---:|---:|---:|
| binary | 1e-3 | 11.79倍 | 14.44倍 |
| binary | 1e-4 | 10.10倍 | 11.03倍 |
| triple | 1e-3 | 1.237倍 | 1.547倍 |
| triple | 1e-4 | 1.154倍 | 1.350倍 |

tripleの追加30%以内は一様30/48条件、LD19/48条件。最大は一様2.47倍、LD3.23倍。
Fejér/標準微分の比の中央値は一様で1.260、1.207、LDで1.199、1.104（各1e-3、1e-4）。
今回の範囲では「Fejérなら標準経路より速い」は成立しない。

binaryの増加半径評価数は192、256、320、384、512、640、768、896で、すべて64の倍数。
close・共鳴・wideでも標準微分／値のみは約7–17倍。
惑星系の小光源では値のみ約0.10–0.31 msに対し微分あり約131–138 ms。
例：case25、一様、1e-3は `0.100627 -> 131.230616 ms`、半径評価 `45 -> 237`。
追加点数だけではこの時間増を説明できない。内部の精度昇格・各段階の時間は今回未計測なので、
原因をそこに断定していない。

## 数値検査

### 値

VBMicrolensingのSinglePoly・MultiPoly・NoPolyに同じレンズ座標・質量・光源円盤・LDを渡し、
`Tol=0, RelTol=1e-6,1e-7` の直接 `MultiMag/MultiMagDark` を使用した。
Python APIに公開されないannuli数などはnullとし、値を推測して補わなかった。

- SinglePoly：460/460経路条件で差が要求相対誤差内。
- MultiPoly：460/460経路条件で差が要求相対誤差内。
- NoPoly：参照を得られた428経路条件のうち416件が要求内、12件は要求外。
  要求外は惑星tripleのLD、case50・54、両精度・3経路で、差は約2.10%、0.304%。
  SinglePolyとMultiPolyはこの2点でもよく一致する。
- NoPolyのLD差は、方式と入力ごとに新規プロセスを起動した12回の再実験でも再現。
  case50のNoPolyは要求を1e-6から1e-7へ厳しくすると
  `2.6829892303 -> 2.7187901407`、SinglePolyは `2.6617780610 -> 2.6617780655`。
  多数決で真値を認定しない。
- 等質量close binaryのcase10・11・14・15では、NoPolyを呼ぶプロセスがSIGSEGVで終了した。
  その後、SinglePoly・MultiPolyのLD参照を別途補完した。失敗時の入力と終了コードも残した。
- binary case26・30、LD、1e-4は値／微分とも未収束。外部supportは完成している。
  VBMとの値の差が要求内でも、収束扱いには変更していない。

### 微分

各レンズ配置のうち標準微分追加費用が最大の円盤を1個選び、全パラメータを検証した。
tripleはcanonical8、binaryは `(x,y,rho,q,s)`。
値のみを相対誤差1e-10で独立に評価する5点有限差分を3刻みで実行し、
刻み間変化と伝播した値の誤差推定を記録した。
検証用基準は以前と同じ `1e-4 + 2e-4*abs(reference)`、参照不確かさはその半分未満を要求。
これはオフラインの実装検査であり、実行時の微分誤差契約や積分制御には使わない。

- binary：最初の50成分条件中34件で参照確定・一致、16件は未確定。
  惑星系case25は差分幅が接触の構造をまたいでいたため、9段階まで刻みを半減して再検査。
  この20成分条件は全件一致し、重複を除く合計50/50件で参照確定・一致した。
  VBM SinglePoly/MultiPolyの一様有限差分でも、初期3刻みがまだ収束していないことを確認した。
  他の3配置のLDは、参照用の厳しい値計算が未収束・誤差infで止まったため、
  この50件には含まない。微分が正しいと認定したわけではない。
- triple：標準微分90/96件一致、Fejér94/96件一致。全96件のスカラー差分参照は検査上確定。
  不一致は惑星系case50・LDのみ。標準微分はy、rho、lens1_xが両精度で基準外、
  Fejérはy、rhoが1e-3で基準外。
- case50の例、標準経路、1e-4：
  `dmu/dy=2.0332208799`、値のみ差分 `2.0300217074`、参照不確かさ約5.0e-6。
  値が収束・微分がfiniteでも、微分精度の証明にはならない。
- case50のLDをVBM SinglePoly/MultiPolyの値から差分する追加照合も実行したが、
  要求1e-9でも差分の刻みに対して値が十分安定せず、独立な微分の真値としては採用しなかった。
  上記の不一致は、あくまでlcbinintの値のみ計算との整合性検査での指摘。

## 再現と保存物

作業ブランチ `experiment/algebraic_boundary`、HEAD `32b43c1824ab27684688e5d866ce416f9eef4f7f`。
今回、productionソースや既存の未コミット変更は変更していない。
直前までの未コミット最適化を含むnativeライブラリを使用。
`provenance.json` に実際のDSOハッシュ、`source.patch` に対象ソースの差分を保存した。

同じcheckoutで、BLASは1スレッド、検証と速度計測は順番に実行する。

```sh
OPENBLAS_NUM_THREADS=1 /home/nunota/.miniconda3/envs/myenv/bin/python evidence/binary_triple_broad_cost/run.py
OPENBLAS_NUM_THREADS=1 /home/nunota/.miniconda3/envs/myenv/bin/python evidence/binary_triple_broad_cost/validate.py
OPENBLAS_NUM_THREADS=1 /home/nunota/.miniconda3/envs/myenv/bin/python evidence/binary_triple_broad_cost/refine_binary_reference.py
OPENBLAS_NUM_THREADS=1 /home/nunota/.miniconda3/envs/myenv/bin/python evidence/binary_triple_broad_cost/vbm_check.py
OPENBLAS_NUM_THREADS=1 /home/nunota/.miniconda3/envs/myenv/bin/python evidence/binary_triple_broad_cost/recover_vbm.py
OPENBLAS_NUM_THREADS=1 /home/nunota/.miniconda3/envs/myenv/bin/python evidence/binary_triple_broad_cost/vbm_fd.py
OPENBLAS_NUM_THREADS=1 /home/nunota/.miniconda3/envs/myenv/bin/python evidence/binary_triple_broad_cost/isolated_vbm.py
OPENBLAS_NUM_THREADS=1 /home/nunota/.miniconda3/envs/myenv/bin/python evidence/binary_triple_broad_cost/summarize.py
```

`run.py` は完成済みの円盤を再計算しない。再測定は保存先を分けて実行する。
入力は `inputs.json`、全時刻サンプル・出力・仕事量・除外は `case-*.json`、
集計は `summary.json`、全照合は `value-checks.json`、差分の全入力と値は `fd-*.json`。
失敗や部分結果も削除していない。`vbm-wrapper-first-attempt/` は公開されていないPython属性を
読もうとして失敗した最初のラッパー実行の記録で、数値的な失敗とは区別する。

速度の次の判断材料はbinaryの小質量比における点数以外の固定費、
tripleのLD微分と値のみ差分の不一致。どちらも今回の計測だけで修正済みとは言わない。
