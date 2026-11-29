# 節点追加なしの微分改善：軽量な候補の比較

2026-10-15。指定checkout `/rogue1_8/nunota/lcbinint/experiments/algebraic_boundary`、branch `experiment/algebraic_boundary`、HEAD `b31db3b3be16f9c573dc81d9c87775a045a4aacc`。前回の入力・3刻み幅FD参照を再利用した。ソース・入力・実行ファイルのhashはprovenance.json。

## 方針と結果

値のtol/reltolのみ。微分誤差適応、強制の追加分割、新しいroot solveは使わない。

最も有望なのは、前回の **全積分区間で座標移動を微分する方式（allmotion）**。今回の追加候補は、これを全面的に上回らなかった。通常API/既定動作への反映は行っていない。

- 7 epoch × 3 tol/reltolで、allmotion・傾き前計算・物理方向先行・端点連立微分・root-pair角幅・既知端点を使う積分則は、baselineと値・節点数が完全一致。
- t=-0.7、tol=reltol=1e-5の dA/ds は baseline 0.02004577、allmotion 0.00693154、VBM FD 約0.00715359。値・節点追加なしでこの成分は改善する。
- t=-0.7のdA/du0は baseline 0.348729、allmotion 0.343418、FD 0.393210。ここは改善していない。+0.78のdA/dsもbaseline約-0.01010、allmotion約-0.01211、FD約-0.001213であり、全面的な精度改善とは言えない。
- 点レンズ極限の既存4ケース（uniform/LD、二つのsource位置）では位置2微分とrho微分を解析式と照合。allmotionと傾き前計算は8/8ケース通過、既存の相対1e-3基準を使用。観測最大差は約1.5e-5。これは非退化な通常例での確認であり、cusp等の保証ではない。

## 数学的に根拠のある軽量な処理

滑らかな局所topologyの下で、R=a(p)+(b(p)-a(p))h(xi)、J=(b-a)h' と書く。

    R_p = (1-h) a_p + h b_p
    J_p = J (b_p-a_p)/(b-a)
    d/dp [f(R,p) J] = (f_p + f_R R_p) J + f J_p

これは連鎖律による恒等式。foldで固定R微分に現れる尖った項を、R_pの項と同じ節点で整理する。通常foldの端点はphi=0、phi_theta=0で定義され、非退化条件の下で陰関数微分を持つ。cusp/接触の縮退や誤ったtopologyには、そのまま保証を拡張できない。

傾きS_p=(b_p-a_p)/(b-a)は区間ごとに一度計算できる。R_p=a_p+(R-a)S_p、または近い右端からb_p-(b-R)S_p、J_p=J S_pと書けば毎節点の除算を取り除ける。`prepare_cached.py`で実装した。allmotionとの値・節点数は21条件すべて一致し、raw tangent差は丸め誤差の範囲。ただし今回の時間比較では独立した有意な高速化は確認できなかった。

## 追加で試した候補

| 候補 | 数式・処理 | 観測と判断 |
|---|---|---|
| earlybasis | 内部X/m0/a微分を後から引く代わりに、物理q/a方向の式を先に組み立てる。逆数差も代数的に整理 | allmotionとほぼ丸め誤差の差。今回の大きなズレの主因は最終の丸め相殺ではない |
| coupledfold | phi=phi_theta=0の2×2陰関数系をlong doubleで解き、既存radiusの下位桁も使う | 新規求根なし。結果はほぼ同じ。追加計算に見合う改善がなく不採用 |
| pairwidth | 端点ごとのIFT差に代えて、既存root pair(m,v)の微分から角幅微分を形成 | 結果はほぼ同じ。追加の2×2計算を採用する根拠なし |
| cubicmap | f(t)=t²(3-2t)。両端でf'=0となる最小次数の多項式変換 | 一部の節点は減るが、微分は改善・悪化が混在 |
| rationalmap | f(t)=t²/[t²+(1-t)²]。両foldの二次消失を保つ有理変換 | -0.7、1e-6では少ない節点で改善するが、1e-5のu0等で悪化。一般採用しない |
| rationalfull | 有理変換と通常Fejer重みを全区間で整合させる | +0.78で節点数が増え、誤差も悪化。不採用 |
| endpointrule | 正則化後に端点がゼロと分かる区間だけ、既存内点と既知ゼロ端点でClenshaw–Curtis積分 | 値・節点数は保持。大きな勾配誤差は解消しない。502の多項式momentを解析値と照合し最大絶対差7.4e-17 |

変数変換の条件はfoldの正則性から導く。レンズパラメータへの経験的閾値や、微分誤差による方式選択は追加していない。正しい変数変換や積分則でも、有限点数で全ケースが改善するとは限らないため、今回改善した点だけで採用を決めない。

## 計算費用

CPU 0、一つのCPU、5反復、方式の順序を交替。tol=reltol=1e-5。同じ6 epochの各中央値を合計して比較。最初のepochは静的rule準備を含むためwarm集計から除外。seed準備は全方式で計測範囲外。

| 方式 | baseline微分経路に対する比 |
|---|---:|
| 全区間の移動微分 | 1.0485 |
| 上記＋傾き前計算 | 1.0476 |
| 前回の固定一回二分 | 1.6136 |

今回の小行列では補正の追加費用は約5%。傾き前計算の差は約0.08%で、測定揺らぎから独立した高速化とは主張しない。全light curve、別geometry、別hardwareに一般化した性能保証ではない。rawはtiming/、設定と集計はtiming.json。

## 判断

軽量な基礎処理としては、固定二分を付けずに全区間の座標移動を整合させる方向が妥当。ただし位置微分や別epochの大きな誤差が残っており、通常APIへの全面採用は保留した。今回の新しい代数整理・高精度端点・角幅公式だけでは、それを解消できなかった。

値tolだけから最終勾配誤差を一律に認証した結果ではない。特にt=0.1のVBM t0 FDは不安定で、q/sのVBMとnative FDも一致しないため、comparison.csvには双方と刻み幅spreadを残している。

## 再現

`bash evidence/holonomic/gradient_light_20261015/run.sh`。既存の現在checkout専用native librariesを使用し、header overlay・compiler scratch・実行結果は同じcheckout内に置く。参照FDは前回の保存済みデータを使用する。時間測定はtime_paired.py、数学的な積分則確認はrule_check.cpp。
