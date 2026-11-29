# 全区間の座標移動補正の採用と残差の切り分け

## 採用した変更

`experiment/algebraic_boundary`, HEAD `b31db3b3be16f9c573dc81d9c87775a045a4aacc` の作業差分。
微分専用 fused API の生成元に、全半径区間の material-map 微分と全周区間の測度微分を反映した。
非物理的な分割端点は固定、非退化な物理 fold の移動は phi=0 の暗黙微分で計算する。

固定された位相構造で R=a+(b-a)h(xi), J=(b-a)h'(xi) とすると、
R_p=(1-h)a_p+h b_p, J_p=J(b_p-a_p)/(b-a) であり、
d(f J)/dp=(f_p+f_R R_p)J+f J_p を積分する。
これは座標変換の微分恒等式であり、倍率許容誤差から勾配誤差を保証する定理ではない。
縮退 fold、位相変化、未証明の frontier coverage の保証は増やしていない。

公開 API に微分誤差パラメータは追加していない。適応判定は従来の倍率 tol/reltol のみ。
`gradient_precision_checked=false` を保持する。

専用ビルド: `bash benchmarks/holonomic/fused_gradient/build_algebraic.sh`。
現 checkout の `build-algebraic-boundary/python-api` のライブラリにリンクする。
notebook の gradient_build 参照のみ新ビルドへ変更。ユーザーのパラメータや保存済み出力は保持。

## 確認

- 研究用の既存7 epoch ×3許容誤差について、公開 Python API と保存済み allmotion の倍率は完全一致。
  物理7勾配の最大 scaled difference は 2.59e-16 以下、全有限。`public_checks.json`。
- 既存 compiled API check: 点レンズ極限の位置・半径微分、無効入力、通常値APIとの共存を通過。
  これは一般の連星勾配精度の証明ではない。
- 現在 notebook にある別設定 (q=1e-3, rho=5e-4, tol=reltol=1e-3) もそのまま実行。
  401/401 倍率と2807/2807微分が有限、倍率収束401/401。精度認証は false。
  `current_notebook_check.json`。notebook の出力セルは再保存していない。

## 残る誤差の調査

比較対象は過去の研究設定 q=1e-4, rho=.05, s=.6, uLD=.5。
倍率の受理後に、勾配積分だけを固定分割する候補を5通り比較した。
微分誤差を見て分割数を変える処理はない。

- weighted_h: 重み付き二重fold区間のみ一段。勾配はほぼ変わらない。
- ordinary_h: 通常区間のみ一段。全区間一段とほぼ同じ改善。
- all_h: 全区間一段。
- ordinary_h_low: 通常区間一段、子の次数を一段下げる。安いが悪化例あり。
- ordinary_h_twice: 通常区間二段。同じ次数を保つ。

全105条件 (5案×7epoch×3tol) で倍率は採用版と完全一致し有限・倍率収束。
比較表には採用版を含め630行 (6案×7epoch×3tol×5物理微分)。
既存の phi/端点精度/座標基底変更が丸め程度しか影響しなかった結果と合わせると、
今回の大きな残差は主に通常区間の勾配積分の解像度不足と判断できる。
通常区間内の具体的な鋭い成分・角度積分との分離までは未確定。

### tol=reltol=1e-5 の例

|epoch|微分|採用版|通常区間二段|native有限差分の中央値|
|---|---|---:|---:|---:|
|-0.7|u0|0.3434183|0.3932596|約0.39327|
|-0.7|s|0.00693154|0.00715428|約0.0071551|
|+0.78|u0|-0.0596491|0.4306337|約0.431952|
|+0.78|s|-0.0121092|-0.00123969|約-0.00121085|

`comparison.csv` に native/VBM の両有限差分と刻み幅によるばらつきを保存。
t=0.1 の VBM t0 差分は不安定、q/s は両実装の差分が一致しないため真値扱いしない。
二段分割でも tol=1e-4 では大きく外れる。保証付きの解決ではない。

### 計算コストと採否

同一CPUに固定、7点中先頭の初期化を除く6点、tol=reltol=1e-5、5反復、
各点中央値の和。seed準備は計時外。採用版を1とした測定値:
通常一段1.53、低次数一段1.27、通常二段2.69。全LCの倍率ではない。
weighted_h の約1.00は計時変動であり高速化とは解釈しない。

軽い座標移動補正は採用。追加固定分割は改善するがコストが大きく、
低次数化で安くすると悪化もあるのでデフォルトには追加しなかった。
次の課題は通常区間内の寄与を分離して、幾何に基づいて必要な箇所へ解像度を配ること。
微分誤差による適応や経験的閾値への置換はしていない。

## 再現と来歴

`bash evidence/holonomic/gradient_adoption_20261015/run.sh`。
前提は現 checkout の native value ビルド、既存 inputs/reference と保存済み allmotion。
旧 gradient_accuracy/light の exact-string patch runner は採用前の生成元を前提とするため、
変更後のソースで再実行しないこと。旧結果は保存済みヘッダ/実行形式のhashを参照。
本追試は更新済み生成元からの専用ビルドを使い、出力は全て現 checkout 内。
`provenance.json` に現在のソース・ヘッダ・候補実行形式・ライブラリhashを保存。
