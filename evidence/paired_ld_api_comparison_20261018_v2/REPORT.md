# LDを対にした光度曲線APIの倍率比較

各ケースの幾何・時刻列を固定し、LD=0（uniform）とlinear LD=0.5の両方で測定した。同一幾何内のパラメータ・時刻列・点数は完全に同じ。元の10種類の幾何・時刻列を残し、close planetaryとequal massを追加した12ケース。broad_sourceとnear_double_rootは同じlens/trajectoryパラメータだが時刻列が異なる別workloadであり、12個の独立なlens配置を意味しない。大光源のLD=0.9は今回の主比較に混ぜない。

**主統計は、幾何ごとの倍率の中央値 [第1四分位, 第3四分位]。各幾何の重みは1で、時刻数や計算時間による重み付け・合計時間での順位付けはしない。IQRは選んだ幾何間のばらつきであり、計測誤差や母集団の信頼区間ではない。**

測定完了: True。幾何×library 60/60、API条件 216/216、各条件7回。1 CPU、float64、公開されているAPIではatol=rtol=1e-3。MicroJAX CPU APIは固定設定でtolを指定できない。VBM 5.6.1は値のみ、autodiff-vbmはVBM 5.5 family。

## 測定境界

各幾何で2つのLD profileと値／値＋全7微分を最初に呼び、初回時間を別記録した。さらに1回ずつ計測外でwarmupした後、4条件（VBMは2条件）の順序を巡回・反転して7 round測定。JAX出力は同期してから時計を止める。同期処理はJAXの3 libraryだけに限定し、同期不要なnative返却値は走査しない。モデル生成、入力配列生成、解析用の微分座標変換は時計の外。定常時間には同じ入力でのAPI内部cache再利用を含む。幾何3件を1 workerにまとめ、同じshapeのJIT graphは再利用する。first_graph_for_shape_profileと初回時間を別々に保存してあり、初回時間をcompileだけの時間とは解釈しない。

比較するJacobianの列は log_s, log_q, u0, alpha_rad, log_rho, log_tE, t0。MicroLUX/MicroJAXは元のVBM alphaへπを足して同じ軌跡へ変換。lcbinintは整理済みの通常LightCurve APIでdefault algebraic_boundaryを使い、値と微分を同じcontrollerで評価する。

## 共通の有限候補での倍率

全5 library、両LD、両モードで全7回の値が有限、微分APIの全成分が有限、lcbinintの最終gradient_validが全成分trueの幾何を共通集合にした（11/12）。uniformとLDありで同じ集合を使う。**これは独立精度認証でもsupport認証でもない。**

含む幾何: ordinary_point, wide_caustic, resonant_uniform, broad_source_uniform, large_source_uniform, notebook_alpha180, near_limb_contact_117, near_double_root, stratified_02, close_planet, equal_mass.

除外した幾何（全実行の表とケース別表には残す）: stratified_00.

倍率 = 相手の時間 / lcbinintの時間。1より大きければlcbinintがその倍率だけ速い。

| 相手 | 値・LDなし | 値・LDあり | 値＋微分・LDなし | 値＋微分・LDあり |
|---|---:|---:|---:|---:|
| VBMicrolensing | 0.75× [0.20, 0.85] | 1.99× [1.30, 2.54] | — | — |
| MicroLUX | 4.75× [2.65, 5.64] | 20.29× [13.33, 48.75] | 11.70× [3.84, 20.06] | 68.37× [23.48, 188.12] |
| MicroJAX | 9.40× [3.97, 10.02] | 9.31× [3.91, 10.73] | 16.51× [6.10, 22.20] | 17.15× [4.42, 23.88] |
| autodiff-vbm | 0.68× [0.19, 0.87] | 1.20× [0.86, 1.49] | 0.64× [0.10, 0.84] | 1.15× [0.74, 1.32] |

## 微分の追加費用とLDの費用

同じroundの時間同士を割って7回の中央値を取り、さらに幾何間の中央値とIQRを取った。共通有限候補集合を使用。各表の1超は速度向上ではなく追加時間の倍率。

| Library | 微分/値・LDなし | 微分/値・LDあり | LD/なし・値 | LD/なし・値＋微分 |
|---|---:|---:|---:|---:|
| VBMicrolensing | — | — | 1.80× [1.32, 12.45] | — |
| MicroLUX | 4.40× [3.41, 4.63] | 4.75× [4.26, 5.11] | 8.28× [5.44, 9.33] | 9.43× [6.66, 9.61] |
| MicroJAX | 3.12× [2.91, 3.37] | 2.62× [2.57, 3.15] | 1.06× [1.01, 1.18] | 1.01× [0.97, 1.04] |
| autodiff-vbm | 1.39× [1.35, 1.42] | 1.50× [1.43, 1.53] | 1.68× [1.13, 5.96] | 1.82× [1.22, 6.30] |
| lcbinint | 1.56× [1.48, 2.10] | 1.68× [1.48, 2.31] | 1.01× [0.99, 1.05] | 1.07× [1.00, 1.13] |

## 全12幾何を残した感度確認

NaNや無効フラグが出た幾何もタイミングを隠さず含める。この表はAPI実行時間の記述統計であり、計算結果が科学的に使えることを意味しない。共通集合からの除外が結論を変えたか、この表で確認できる。

倍率 = 相手の時間 / lcbinintの時間。1より大きければlcbinintがその倍率だけ速い。

| 相手 | 値・LDなし | 値・LDあり | 値＋微分・LDなし | 値＋微分・LDあり |
|---|---:|---:|---:|---:|
| VBMicrolensing | 0.72× [0.21, 0.82] | 2.05× [1.35, 3.07] | — | — |
| MicroLUX | 4.76× [2.93, 5.63] | 27.36× [13.77, 47.62] | 10.01× [3.23, 18.51] | 52.04× [22.62, 171.40] |
| MicroJAX | 8.59× [4.03, 9.74] | 8.57× [3.93, 10.44] | 16.35× [4.98, 20.83] | 16.38× [3.71, 20.59] |
| autodiff-vbm | 0.67× [0.20, 0.87] | 1.20× [0.88, 1.52] | 0.62× [0.10, 0.83] | 1.05× [0.64, 1.28] |

## 入力タイプ別のLD追加費用

以下は入力に基づく記述的な小分類で、solver routeの認証や独立な母集団の層化ではない。共通有限候補集合を使用し、各群の各ケースを等重みで扱う。全12ケース・全群の統計はsummary.jsonにも保存した。

| Group | Library | LD/なし・値 | LD/なし・値＋微分 |
|---|---|---:|---:|
| small_source_controls (n=4) | VBMicrolensing | 1.01× [1.01, 1.20] | — |
| small_source_controls (n=4) | MicroLUX | 5.90× [3.27, 8.39] | 7.62× [5.42, 9.48] |
| small_source_controls (n=4) | MicroJAX | 1.06× [1.04, 1.12] | 1.01× [1.00, 1.07] |
| small_source_controls (n=4) | autodiff-vbm | 1.05× [0.99, 1.09] | 1.08× [1.06, 1.15] |
| small_source_controls (n=4) | lcbinint | 0.99× [0.99, 1.00] | 1.00× [1.00, 1.01] |
| caustic_trajectories (n=3) | VBMicrolensing | 1.80× [1.71, 2.15] | — |
| caustic_trajectories (n=3) | MicroLUX | 9.37× [9.33, 9.48] | 9.80× [9.70, 9.88] |
| caustic_trajectories (n=3) | MicroJAX | 1.09× [1.05, 1.12] | 1.04× [0.99, 1.05] |
| caustic_trajectories (n=3) | autodiff-vbm | 1.68× [1.58, 1.74] | 1.82× [1.70, 1.96] |
| caustic_trajectories (n=3) | lcbinint | 1.01× [0.98, 1.02] | 1.07× [1.03, 1.08] |
| stress_probes (n=4) | VBMicrolensing | 13.64× [12.69, 18.38] | — |
| stress_probes (n=4) | MicroLUX | 6.51× [5.84, 7.45] | 7.67× [7.07, 8.26] |
| stress_probes (n=4) | MicroJAX | 1.11× [1.00, 1.22] | 0.92× [0.82, 1.02] |
| stress_probes (n=4) | autodiff-vbm | 8.02× [6.15, 49.72] | 8.41× [6.50, 56.21] |
| stress_probes (n=4) | lcbinint | 1.06× [1.05, 1.08] | 1.17× [1.13, 1.21] |

case名のuniform等は元データの識別子を保持したもの。今回のLD条件はprofile列で判断する。`case_ratios.tsv`には各ケースの時間中央値と倍率を保存した。


## ケース別倍率（相手 / lcbinint）

| Geometry | LD | mode | VBM | MicroLUX | MicroJAX | autodiff-vbm |
|---|---|---|---:|---:|---:|---:|
| ordinary_point | uniform | value | 0.769× | 5.665× | 9.454× | 0.860× |
| ordinary_point | uniform | gradient | — | 11.703× | 30.609× | 0.607× |
| ordinary_point | linear_ld05 | value | 0.780× | 20.291× | 10.150× | 0.726× |
| ordinary_point | linear_ld05 | gradient | — | 68.365× | 31.078× | 0.650× |
| wide_caustic | uniform | value | 0.920× | 10.084× | 9.402× | 0.886× |
| wide_caustic | uniform | gradient | — | 29.503× | 19.460× | 0.822× |
| wide_caustic | linear_ld05 | value | 2.248× | 92.106× | 9.315× | 1.448× |
| wide_caustic | linear_ld05 | gradient | — | 268.916× | 17.146× | 1.394× |
| resonant_uniform | uniform | value | 0.745× | 5.623× | 9.414× | 0.677× |
| resonant_uniform | uniform | gradient | — | 16.953× | 16.183× | 0.642× |
| resonant_uniform | linear_ld05 | value | 1.197× | 53.178× | 10.117× | 1.197× |
| resonant_uniform | linear_ld05 | gradient | — | 154.674× | 15.612× | 1.240× |
| broad_source_uniform | uniform | value | 0.214× | 2.104× | 3.480× | 0.207× |
| broad_source_uniform | uniform | gradient | — | 3.041× | 4.000× | 0.106× |
| broad_source_uniform | linear_ld05 | value | 2.831× | 18.402× | 3.962× | 1.205× |
| broad_source_uniform | linear_ld05 | gradient | — | 24.202× | 3.435× | 0.592× |
| large_source_uniform | uniform | value | 0.134× | 1.346× | 3.853× | 0.128× |
| large_source_uniform | uniform | gradient | — | 3.296× | 6.896× | 0.093× |
| large_source_uniform | linear_ld05 | value | 3.795× | 7.823× | 3.622× | 1.152× |
| large_source_uniform | linear_ld05 | gradient | — | 22.760× | 5.042× | 0.832× |
| notebook_alpha180 | uniform | value | 1.052× | 11.475× | 10.985× | 0.997× |
| notebook_alpha180 | uniform | gradient | — | 27.719× | 16.507× | 0.744× |
| notebook_alpha180 | linear_ld05 | value | 1.989× | 111.784× | 13.127× | 1.542× |
| notebook_alpha180 | linear_ld05 | gradient | — | 268.083× | 17.308× | 1.183× |
| near_limb_contact_117 | uniform | value | 0.184× | 3.204× | 4.091× | 0.182× |
| near_limb_contact_117 | uniform | gradient | — | 4.392× | 5.302× | 0.101× |
| near_limb_contact_117 | linear_ld05 | value | 2.111× | 14.209× | 3.850× | 29.832× |
| near_limb_contact_117 | linear_ld05 | gradient | — | 22.212× | 3.796× | 17.424× |
| near_double_root | uniform | value | 0.158× | 1.937× | 2.305× | 0.154× |
| near_double_root | uniform | gradient | — | 2.926× | 2.951× | 0.089× |
| near_double_root | linear_ld05 | value | 1.940× | 12.459× | 2.653× | 0.817× |
| near_double_root | linear_ld05 | gradient | — | 17.983× | 2.459× | 0.431× |
| stratified_00 | uniform | value | 0.386× | 4.766× | 7.787× | 0.367× |
| stratified_00 | uniform | gradient | — | 0.109× | 0.169× | 0.004× |
| stratified_00 | linear_ld05 | value | 5.064× | 45.770× | 7.820× | 1.516× |
| stratified_00 | linear_ld05 | gradient | — | 1.007× | 0.142× | 0.018× |
| stratified_02 | uniform | value | 0.698× | 5.141× | 10.583× | 0.661× |
| stratified_02 | uniform | gradient | — | 23.169× | 24.945× | 0.922× |
| stratified_02 | linear_ld05 | value | 0.695× | 44.327× | 13.764× | 0.681× |
| stratified_02 | linear_ld05 | gradient | — | 221.574× | 30.452× | 0.956× |
| close_planet | uniform | value | 7.838× | 4.745× | 10.593× | 7.560× |
| close_planet | uniform | gradient | — | 8.322× | 30.789× | 7.141× |
| close_planet | linear_ld05 | value | 7.998× | 12.191× | 11.312× | 7.966× |
| close_planet | linear_ld05 | gradient | — | 35.721× | 31.218× | 7.800× |
| equal_mass | uniform | value | 0.789× | 4.155× | 6.116× | 0.737× |
| equal_mass | uniform | gradient | — | 16.107× | 17.568× | 0.862× |
| equal_mass | linear_ld05 | value | 1.400× | 34.430× | 6.105× | 0.899× |
| equal_mass | linear_ld05 | gradient | — | 151.025× | 17.213× | 1.149× |

## 数値診断

quality in summary.json retains finite counts across all 7 repeats, last-output finite counts, lcbinint status/convergence/gradient-valid counts, numerical repeat variation, and value/gradient-mode differences. All numerical candidates and timing samples are in each shard/raw.npz. Cross-library deviations are also recorded: VBM and autodiff-vbm count as one family in the value consensus; gradient rows with a nonfinite value or an invalid lcbinint flag are excluded from the gradient consensus. These medians are descriptive, not truth references. Finite outputs and gradient_valid do not certify independent accuracy; support_unproven is retained. The common finite subset must not be described as accuracy-matched.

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
| wide_caustic | uniform | VBMicrolensing | 401/401 | — | — | — | — |
| wide_caustic | uniform | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| wide_caustic | uniform | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| wide_caustic | uniform | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| wide_caustic | uniform | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 358, '2': 43} | 2807 |
| wide_caustic | linear_ld05 | VBMicrolensing | 401/401 | — | — | — | — |
| wide_caustic | linear_ld05 | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| wide_caustic | linear_ld05 | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| wide_caustic | linear_ld05 | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| wide_caustic | linear_ld05 | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 358, '2': 43} | 2807 |
| resonant_uniform | uniform | VBMicrolensing | 401/401 | — | — | — | — |
| resonant_uniform | uniform | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| resonant_uniform | uniform | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| resonant_uniform | uniform | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| resonant_uniform | uniform | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 211, '2': 190} | 2807 |
| resonant_uniform | linear_ld05 | VBMicrolensing | 401/401 | — | — | — | — |
| resonant_uniform | linear_ld05 | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| resonant_uniform | linear_ld05 | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| resonant_uniform | linear_ld05 | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| resonant_uniform | linear_ld05 | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 217, '2': 184} | 2807 |
| broad_source_uniform | uniform | VBMicrolensing | 401/401 | — | — | — | — |
| broad_source_uniform | uniform | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| broad_source_uniform | uniform | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| broad_source_uniform | uniform | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| broad_source_uniform | uniform | lcbinint | 401/401 | 401/401 | 2807/2807 | {'2': 401} | 2807 |
| broad_source_uniform | linear_ld05 | VBMicrolensing | 401/401 | — | — | — | — |
| broad_source_uniform | linear_ld05 | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| broad_source_uniform | linear_ld05 | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| broad_source_uniform | linear_ld05 | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| broad_source_uniform | linear_ld05 | lcbinint | 401/401 | 401/401 | 2807/2807 | {'2': 401} | 2807 |
| large_source_uniform | uniform | VBMicrolensing | 401/401 | — | — | — | — |
| large_source_uniform | uniform | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| large_source_uniform | uniform | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| large_source_uniform | uniform | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| large_source_uniform | uniform | lcbinint | 401/401 | 401/401 | 2807/2807 | {'2': 401} | 2807 |
| large_source_uniform | linear_ld05 | VBMicrolensing | 401/401 | — | — | — | — |
| large_source_uniform | linear_ld05 | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| large_source_uniform | linear_ld05 | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| large_source_uniform | linear_ld05 | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| large_source_uniform | linear_ld05 | lcbinint | 401/401 | 401/401 | 2807/2807 | {'2': 401} | 2807 |
| notebook_alpha180 | uniform | VBMicrolensing | 401/401 | — | — | — | — |
| notebook_alpha180 | uniform | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| notebook_alpha180 | uniform | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| notebook_alpha180 | uniform | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| notebook_alpha180 | uniform | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 354, '2': 47} | 2807 |
| notebook_alpha180 | linear_ld05 | VBMicrolensing | 401/401 | — | — | — | — |
| notebook_alpha180 | linear_ld05 | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| notebook_alpha180 | linear_ld05 | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| notebook_alpha180 | linear_ld05 | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| notebook_alpha180 | linear_ld05 | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 356, '2': 45} | 2807 |
| near_limb_contact_117 | uniform | VBMicrolensing | 27/27 | — | — | — | — |
| near_limb_contact_117 | uniform | MicroLUX | 27/27 | 27/27 | 189/189 | — | — |
| near_limb_contact_117 | uniform | MicroJAX | 27/27 | 27/27 | 189/189 | — | — |
| near_limb_contact_117 | uniform | autodiff-vbm | 27/27 | 27/27 | 189/189 | — | — |
| near_limb_contact_117 | uniform | lcbinint | 27/27 | 27/27 | 189/189 | {'2': 27} | 189 |
| near_limb_contact_117 | linear_ld05 | VBMicrolensing | 27/27 | — | — | — | — |
| near_limb_contact_117 | linear_ld05 | MicroLUX | 27/27 | 27/27 | 189/189 | — | — |
| near_limb_contact_117 | linear_ld05 | MicroJAX | 27/27 | 27/27 | 189/189 | — | — |
| near_limb_contact_117 | linear_ld05 | autodiff-vbm | 27/27 | 27/27 | 189/189 | — | — |
| near_limb_contact_117 | linear_ld05 | lcbinint | 27/27 | 27/27 | 189/189 | {'2': 27} | 189 |
| near_double_root | uniform | VBMicrolensing | 30/30 | — | — | — | — |
| near_double_root | uniform | MicroLUX | 30/30 | 30/30 | 210/210 | — | — |
| near_double_root | uniform | MicroJAX | 30/30 | 30/30 | 210/210 | — | — |
| near_double_root | uniform | autodiff-vbm | 30/30 | 30/30 | 210/210 | — | — |
| near_double_root | uniform | lcbinint | 30/30 | 30/30 | 210/210 | {'2': 30} | 210 |
| near_double_root | linear_ld05 | VBMicrolensing | 30/30 | — | — | — | — |
| near_double_root | linear_ld05 | MicroLUX | 30/30 | 30/30 | 210/210 | — | — |
| near_double_root | linear_ld05 | MicroJAX | 30/30 | 30/30 | 210/210 | — | — |
| near_double_root | linear_ld05 | autodiff-vbm | 30/30 | 30/30 | 210/210 | — | — |
| near_double_root | linear_ld05 | lcbinint | 30/30 | 30/30 | 210/210 | {'2': 30} | 210 |
| stratified_00 | uniform | VBMicrolensing | 27/27 | — | — | — | — |
| stratified_00 | uniform | MicroLUX | 27/27 | 27/27 | 189/189 | — | — |
| stratified_00 | uniform | MicroJAX | 25/27 | 25/27 | 189/189 | — | — |
| stratified_00 | uniform | autodiff-vbm | 27/27 | 27/27 | 189/189 | — | — |
| stratified_00 | uniform | lcbinint | 27/27 | 27/27 | 189/189 | {'2': 27} | 182 |
| stratified_00 | linear_ld05 | VBMicrolensing | 27/27 | — | — | — | — |
| stratified_00 | linear_ld05 | MicroLUX | 27/27 | 27/27 | 189/189 | — | — |
| stratified_00 | linear_ld05 | MicroJAX | 25/27 | 25/27 | 189/189 | — | — |
| stratified_00 | linear_ld05 | autodiff-vbm | 27/27 | 27/27 | 189/189 | — | — |
| stratified_00 | linear_ld05 | lcbinint | 27/27 | 27/27 | 189/189 | {'2': 27} | 182 |
| stratified_02 | uniform | VBMicrolensing | 25/25 | — | — | — | — |
| stratified_02 | uniform | MicroLUX | 25/25 | 25/25 | 175/175 | — | — |
| stratified_02 | uniform | MicroJAX | 25/25 | 25/25 | 175/175 | — | — |
| stratified_02 | uniform | autodiff-vbm | 25/25 | 25/25 | 175/175 | — | — |
| stratified_02 | uniform | lcbinint | 25/25 | 25/25 | 175/175 | {'0': 25} | 175 |
| stratified_02 | linear_ld05 | VBMicrolensing | 25/25 | — | — | — | — |
| stratified_02 | linear_ld05 | MicroLUX | 25/25 | 25/25 | 175/175 | — | — |
| stratified_02 | linear_ld05 | MicroJAX | 25/25 | 25/25 | 175/175 | — | — |
| stratified_02 | linear_ld05 | autodiff-vbm | 25/25 | 25/25 | 175/175 | — | — |
| stratified_02 | linear_ld05 | lcbinint | 25/25 | 25/25 | 175/175 | {'0': 25} | 175 |
| close_planet | uniform | VBMicrolensing | 401/401 | — | — | — | — |
| close_planet | uniform | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| close_planet | uniform | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| close_planet | uniform | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| close_planet | uniform | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 401} | 2807 |
| close_planet | linear_ld05 | VBMicrolensing | 401/401 | — | — | — | — |
| close_planet | linear_ld05 | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| close_planet | linear_ld05 | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| close_planet | linear_ld05 | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| close_planet | linear_ld05 | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 401} | 2807 |
| equal_mass | uniform | VBMicrolensing | 401/401 | — | — | — | — |
| equal_mass | uniform | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| equal_mass | uniform | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| equal_mass | uniform | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| equal_mass | uniform | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 398, '2': 3} | 2807 |
| equal_mass | linear_ld05 | VBMicrolensing | 401/401 | — | — | — | — |
| equal_mass | linear_ld05 | MicroLUX | 401/401 | 401/401 | 2807/2807 | — | — |
| equal_mass | linear_ld05 | MicroJAX | 401/401 | 401/401 | 2807/2807 | — | — |
| equal_mass | linear_ld05 | autodiff-vbm | 401/401 | 401/401 | 2807/2807 | — | — |
| equal_mass | linear_ld05 | lcbinint | 401/401 | 401/401 | 2807/2807 | {'0': 398, '2': 3} | 2807 |

## 来歴と再開

inputs.jsonに元データのhashと採用した幾何・時刻列を固定。manifest.json、worker.py、coordinator.py、loaded_modules、external-provenance.jsonにCPU/build/source/native identitiesを記録。元の未コミット整理差分と先行比較は保全している。外部libraryやsolver toleranceは変更していない。MicroLUXの既存nativeはhashを固定しており、source HEADからbuild provenanceを推測しない。

Reproduce/resume with the existing myenv Python: `python coordinator.py`. All completed geometry/library shards are reused only under the same manifest. `python analyze.py` regenerates statistics and figures without solver calls. Existing failed jobs/logs must be preserved before retry.

The cohort is selected for coverage, not iid sampling; no universal speed claim follows. First-call/JIT cost is outside the primary steady-state ratios and remains separately available. Warnings/capacity messages remain in jobs/*/worker.log.
