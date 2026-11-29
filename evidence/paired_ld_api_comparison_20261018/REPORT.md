# LDを対にした光度曲線APIの倍率比較

各幾何をLD=0（uniform）とlinear LD=0.5の両方で測定した。同一幾何内のパラメータ・時刻列・点数は完全に同じ。元の10種類の幾何・時刻列を残し、close planetaryとequal massを追加した12種類。大光源のLD=0.9は今回の主比較に混ぜない。

**主統計は、幾何ごとの倍率の中央値 [第1四分位, 第3四分位]。各幾何の重みは1で、時刻数や計算時間による重み付け・合計時間での順位付けはしない。IQRは選んだ幾何間のばらつきであり、計測誤差や母集団の信頼区間ではない。**

測定完了: False。幾何×library 5/60、API条件 18/216、各条件7回。1 CPU、float64、公開されているAPIではatol=rtol=1e-3。MicroJAX CPU APIは固定設定でtolを指定できない。VBM 5.6.1は値のみ、autodiff-vbmはVBM 5.5 family。

## 測定境界

各幾何で2つのLD profileと値／値＋全7微分を最初に呼び、初回時間を別記録した。さらに1回ずつ計測外でwarmupした後、4条件（VBMは2条件）の順序を巡回・反転して7 round測定。JAX出力は同期してから時計を止める。モデル生成、入力配列生成、解析用の微分座標変換は時計の外。定常時間には同じ入力でのAPI内部cache再利用を含む。幾何3件を1 workerにまとめ、同じshapeのJIT graphは再利用する。first_graph_for_shape_profileと初回時間を別々に保存してあり、初回時間をcompileだけの時間とは解釈しない。

比較するJacobianの列は log_s, log_q, u0, alpha_rad, log_rho, log_tE, t0。MicroLUX/MicroJAXは元のVBM alphaへπを足して同じ軌跡へ変換。lcbinintは整理済みの通常LightCurve APIでdefault algebraic_boundaryを使い、値と微分を同じcontrollerで評価する。

## 共通の有限候補での倍率

全5 library、両LD、両モードで全7回の値が有限、微分APIの全成分が有限、lcbinintの最終gradient_validが全成分trueの幾何を共通集合にした（1/12）。uniformとLDありで同じ集合を使う。**これは独立精度認証でもsupport認証でもない。**

含む幾何: ordinary_point.

除外した幾何（全実行の表とケース別表には残す）: wide_caustic, resonant_uniform, broad_source_uniform, large_source_uniform, notebook_alpha180, near_limb_contact_117, near_double_root, stratified_00, stratified_02, close_planet, equal_mass.

倍率 = 相手の時間 / lcbinintの時間。1より大きければlcbinintがその倍率だけ速い。

| 相手 | 値・LDなし | 値・LDあり | 値＋微分・LDなし | 値＋微分・LDあり |
|---|---:|---:|---:|---:|
| VBMicrolensing | 0.82× [0.82, 0.82] | 0.83× [0.83, 0.83] | — | — |
| MicroLUX | 5.61× [5.61, 5.61] | 20.23× [20.23, 20.23] | 11.78× [11.78, 11.78] | 67.38× [67.38, 67.38] |
| MicroJAX | 9.40× [9.40, 9.40] | 10.05× [10.05, 10.05] | 30.53× [30.53, 30.53] | 30.98× [30.98, 30.98] |
| autodiff-vbm | 0.84× [0.84, 0.84] | 0.71× [0.71, 0.71] | 0.62× [0.62, 0.62] | 0.64× [0.64, 0.64] |

## 微分の追加費用とLDの費用

同じroundの時間同士を割って7回の中央値を取り、さらに幾何間の中央値とIQRを取った。共通有限候補集合を使用。各表の1超は速度向上ではなく追加時間の倍率。

| Library | 微分/値・LDなし | 微分/値・LDあり | LD/なし・値 | LD/なし・値＋微分 |
|---|---:|---:|---:|---:|
| VBMicrolensing | — | — | 1.01× [1.01, 1.01] | — |
| MicroLUX | 3.06× [3.06, 3.06] | 4.85× [4.85, 4.85] | 3.59× [3.59, 3.59] | 5.69× [5.69, 5.69] |
| MicroJAX | 4.70× [4.70, 4.70] | 4.49× [4.49, 4.49] | 1.06× [1.06, 1.06] | 1.01× [1.01, 1.01] |
| autodiff-vbm | 1.04× [1.04, 1.04] | 1.31× [1.31, 1.31] | 0.83× [0.83, 0.83] | 1.04× [1.04, 1.04] |
| lcbinint | 1.47× [1.47, 1.47] | 1.48× [1.48, 1.48] | 1.01× [1.01, 1.01] | 1.00× [1.00, 1.00] |

## 全12幾何を残した感度確認

NaNや無効フラグが出た幾何もタイミングを隠さず含める。この表はAPI実行時間の記述統計であり、計算結果が科学的に使えることを意味しない。共通集合からの除外が結論を変えたか、この表で確認できる。

倍率 = 相手の時間 / lcbinintの時間。1より大きければlcbinintがその倍率だけ速い。

| 相手 | 値・LDなし | 値・LDあり | 値＋微分・LDなし | 値＋微分・LDあり |
|---|---:|---:|---:|---:|
| VBMicrolensing | 0.82× [0.82, 0.82] | 0.83× [0.83, 0.83] | — | — |
| MicroLUX | 5.61× [5.61, 5.61] | 20.23× [20.23, 20.23] | 11.78× [11.78, 11.78] | 67.38× [67.38, 67.38] |
| MicroJAX | 9.40× [9.40, 9.40] | 10.05× [10.05, 10.05] | 30.53× [30.53, 30.53] | 30.98× [30.98, 30.98] |
| autodiff-vbm | 0.84× [0.84, 0.84] | 0.71× [0.71, 0.71] | 0.62× [0.62, 0.62] | 0.64× [0.64, 0.64] |

## ケース別倍率（相手 / lcbinint）

| Geometry | LD | mode | VBM | MicroLUX | MicroJAX | autodiff-vbm |
|---|---|---|---:|---:|---:|---:|
| ordinary_point | uniform | value | 0.817× | 5.609× | 9.401× | 0.844× |
| ordinary_point | uniform | gradient | — | 11.783× | 30.526× | 0.617× |
| ordinary_point | linear_ld05 | value | 0.826× | 20.225× | 10.054× | 0.715× |
| ordinary_point | linear_ld05 | gradient | — | 67.378× | 30.980× | 0.642× |
| wide_caustic | uniform | value | — | — | — | — |
| wide_caustic | uniform | gradient | — | — | — | — |
| wide_caustic | linear_ld05 | value | — | — | — | — |
| wide_caustic | linear_ld05 | gradient | — | — | — | — |
| resonant_uniform | uniform | value | — | — | — | — |
| resonant_uniform | uniform | gradient | — | — | — | — |
| resonant_uniform | linear_ld05 | value | — | — | — | — |
| resonant_uniform | linear_ld05 | gradient | — | — | — | — |
| broad_source_uniform | uniform | value | — | — | — | — |
| broad_source_uniform | uniform | gradient | — | — | — | — |
| broad_source_uniform | linear_ld05 | value | — | — | — | — |
| broad_source_uniform | linear_ld05 | gradient | — | — | — | — |
| large_source_uniform | uniform | value | — | — | — | — |
| large_source_uniform | uniform | gradient | — | — | — | — |
| large_source_uniform | linear_ld05 | value | — | — | — | — |
| large_source_uniform | linear_ld05 | gradient | — | — | — | — |
| notebook_alpha180 | uniform | value | — | — | — | — |
| notebook_alpha180 | uniform | gradient | — | — | — | — |
| notebook_alpha180 | linear_ld05 | value | — | — | — | — |
| notebook_alpha180 | linear_ld05 | gradient | — | — | — | — |
| near_limb_contact_117 | uniform | value | — | — | — | — |
| near_limb_contact_117 | uniform | gradient | — | — | — | — |
| near_limb_contact_117 | linear_ld05 | value | — | — | — | — |
| near_limb_contact_117 | linear_ld05 | gradient | — | — | — | — |
| near_double_root | uniform | value | — | — | — | — |
| near_double_root | uniform | gradient | — | — | — | — |
| near_double_root | linear_ld05 | value | — | — | — | — |
| near_double_root | linear_ld05 | gradient | — | — | — | — |
| stratified_00 | uniform | value | — | — | — | — |
| stratified_00 | uniform | gradient | — | — | — | — |
| stratified_00 | linear_ld05 | value | — | — | — | — |
| stratified_00 | linear_ld05 | gradient | — | — | — | — |
| stratified_02 | uniform | value | — | — | — | — |
| stratified_02 | uniform | gradient | — | — | — | — |
| stratified_02 | linear_ld05 | value | — | — | — | — |
| stratified_02 | linear_ld05 | gradient | — | — | — | — |
| close_planet | uniform | value | — | — | — | — |
| close_planet | uniform | gradient | — | — | — | — |
| close_planet | linear_ld05 | value | — | — | — | — |
| close_planet | linear_ld05 | gradient | — | — | — | — |
| equal_mass | uniform | value | — | — | — | — |
| equal_mass | uniform | gradient | — | — | — | — |
| equal_mass | linear_ld05 | value | — | — | — | — |
| equal_mass | linear_ld05 | gradient | — | — | — | — |

## 数値診断

quality in summary.json retains finite counts across all 7 repeats, last-output finite counts, lcbinint status/convergence/gradient-valid counts, numerical repeat variation, and value/gradient-mode differences. All numerical candidates and timing samples are in each shard/raw.npz. Finite outputs and gradient_valid do not certify independent accuracy; support_unproven is retained. The common finite subset must not be described as accuracy-matched.

| Geometry | LD | Library | 値の有限数 | 微分モード値の有限数 | 微分有限成分 | LC status counts | LC valid components |
|---|---|---|---:|---:|---:|---|---|
| ordinary_point | uniform | VBMicrolensing | 401/401 | — | — | — | — |
| ordinary_point | uniform | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| ordinary_point | uniform | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| ordinary_point | uniform | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| ordinary_point | uniform | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 401} | 2807 |
| ordinary_point | linear_ld05 | VBMicrolensing | 401/401 | — | — | — | — |
| ordinary_point | linear_ld05 | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| ordinary_point | linear_ld05 | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| ordinary_point | linear_ld05 | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| ordinary_point | linear_ld05 | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 401} | 2807 |

## 来歴と再開

inputs.jsonに元データのhashと採用した幾何・時刻列を固定。manifest.json、worker.py、coordinator.py、loaded_modules、external-provenance.jsonにCPU/build/source/native identitiesを記録。元の未コミット整理差分と先行比較は保全している。外部libraryやsolver toleranceは変更していない。MicroLUXの既存nativeはhashを固定しており、source HEADからbuild provenanceを推測しない。

Reproduce/resume with the existing myenv Python: `python coordinator.py`. All completed geometry/library shards are reused only under the same manifest. `python analyze.py` regenerates statistics and figures without solver calls. Existing failed jobs/logs must be preserved before retry.

The cohort is selected for coverage, not iid sampling; no universal speed claim follows. First-call/JIT cost is outside the primary steady-state ratios and remains separately available. Warnings/capacity messages remain in jobs/*/worker.log.
