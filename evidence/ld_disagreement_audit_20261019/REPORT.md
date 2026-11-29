# LD値の不一致の切り分け

対象は先のpaired_ld_api_comparison_20261018_v2で差が大きかったbroad_source_uniform、large_source_uniform、near_limb_contact_117。保存データから14時刻を選び、同じパラメータ・時刻・LD係数で再計算した。値の照合であり、微分精度や速度の再認証ではない。solverや外部libraryのソースは変更していない。

## 判定

1. broad_sourceの最大3.58%差は、VBM系のLD円環積分の早期停止で説明できた。厳しい設定と別方式のLD再構成がlcbinint側の値を支持する。
2. MicroLUXの約0.18%の系統差は、公開APIの固定10円環によるLD離散化で再現した。tolの強化は円環数を増やさず、この差を解消しない。
3. case117のautodiff-vbmとの差も厳しい設定で縮む。一方、公式VBMの丸め不安定性は残り、MicroJAX固定経路の約0.1%差も未解消。別の内部適応積分を試したが失敗フラグが立ち、正解として採用できなかった。
4. lcbinintも元のtol=1e-3で厳密ではなく、選択点の値＋微分経路の値はtol=1e-5への変更で最大約0.0121%変わる。tol=1e-7では7/28点が値未収束で、候補値の一致を認証と呼ばない。support_unprovenも解消していない。

## 1. broad_sourceの3.58%差

s=0.6,q=1e-4,rho=0.05、t=-0.272 d、linear LD=0.5。

| 設定・方式 | 倍率A |
|---|---:|
| lcbinint、tol=rtol=1e-3 | 38.18641608 |
| autodiff-vbm、tol=rtol=1e-3 | 36.86729142 |
| autodiff-vbm、tol=rtol=1e-5 | 38.18641728 |
| autodiff-vbm、tol=rtol=1e-7 | 38.18641683 |
| lcbinint、tol=rtol=1e-7 | 38.18641660 |
| VBM一様光源から独立のLD重み積分、512点 | 38.18641784 |
| lcbinint一様光源から同じ積分、512点 | 38.18641785 |

正側t=+0.272でも同じ傾向。以前の3.58%はautodiff-vbmを分母とした相対差。以下の収束集計ではlcbinintを分母としており、同じ差が約3.45%となる。

### 早期停止の機構

公式VBMでも同様にloose設定で36.86741544を返す。コードのBinaryMagDarkは最初に中心点と外縁の一様円盤の値を比較してLD円環の誤差を推定し、絶対または相対閾値を満たせば細分化を止める。

この点の一様円盤の値は36.86727442。初期のLD誤差推定は約0.021989だが、相対閾値は0.001×36.8673≈0.036867なので、円環を細分化せず停止できてしまう。実際のLD補正は約1.319であり、この誤差推定は内部のLD寄与を捉えていない。初期値が一様光源の値にほぼ一致することも確認した。

- 絶対許容誤差だけ1e-7、RelTol=1e-3のまま: 36.86741544（改善しない）。
- RelTolだけ1e-7、Tol=1e-3: 38.18607445へ移る。
- loose設定のままminannuli=2を指定: 38.17963742へ移る。

これらは公式VBM上の制御実験。autodiff-vbmのvendoredコードにも同じ停止条件があり、公開APIのtol/rtol同時スイープで同じ現象が解消した。ただし公式VBMは他の点で厳しい設定でも別の外れ値を返すため、厳しいVBMの全出力を真値とは扱わない。

証拠: annulus_stop.json、sweep.json、radial_identity.json。

## 2. MicroLUX: 固定10円環

ソースmodel.pyのbinary_magはLDを等面積の10円環で近似し、各円環の平均輝度で一様光源の差分フラックスを重み付けする。n_annuliのdefaultは10。docstringにも非適応でLD誤差はtolで保証されないと明記されている。

一様光源計算をVBM／lcbinintに置き換えても10円環の値を再現し、円環数を増やすとlcbinintの直接LD値に近づいた。

| 入力 | MicroLUX tol=1e-7 | 別engineの10円環 | 160円環 | 別重み積分512点／直接LD |
|---|---:|---:|---:|---:|
| broad_source, t=0 | 42.78236402 | 42.78236402 | 42.86022657 | 約42.861459 |
| large_source, t=0 | 4.39459404 | 4.39459403 | 4.40231606 | 約4.402439 |
| case117, t=0 | 12.83759326 | 12.83759325 | 12.86087120 | 約12.861240 |

この系統差をlcbinintの像の取りこぼしと解釈する証拠は得られなかった。

### MicroLUXの容量警告

一部の接触・難所では、tolを厳しくするとdefault_strategyのsampling容量478を超える警告が出た。選択時刻で値が大きく外れる追試も保存した（例: broad_sourceの一様t=-0.5は厳しい設定で29.8988、他の収束候補は25.4791）。厳しいtolだけを理由にMicroLUXを参照にはしない。今回default_strategyを拡張した再試験は行っていない。

証拠: microlux_sweep.json、microlux.log、radial_identity.json。円環数変更は公開APIを変更せず、別の再構成計算で行った。

## 3. case117とMicroJAXの残差

接触時刻t=+1.671007233467463、LD=0.5:

| 方式 | A |
|---|---:|
| MicroJAX、先の公開CPU固定経路 | 7.45399601 |
| lcbinint、先の値＋微分API、tol=1e-3 | 7.46218916 |
| lcbinint、tol=1e-5 | 7.46165358 |
| lcbinint、tol=1e-7 | 7.46165466 |
| autodiff-vbm、tol=1e-7 | 7.46165680 |
| lcbinint一様光源からLDを再構成、32/128/512点 | 7.461654667 / 7.461654666 / 7.461654665 |

MicroJAXは安定した候補群から約0.103%低い。公開CPU計算は固定のsupport trace・固定積分規則で、要求tolによる適応精度保証を持たない。別の内部mag_limb_dark_cartesian_adaptive（rtol=1e-6,n_limb=96）を試すと7.47418893、estimated_error≈0.831、status=393216を返した。statusはANGULAR_MOMENT_TOPOLOGYとANGULAR_MOMENT_EXHAUSTEDで、成功結果ではない。この出力を参照に採用しない。

観測上は公開MicroJAXの接触点精度の残差があるが、固定経路内の具体的な支持領域・根・積分次数のどれが原因かは未確定。独立VBM一様光源を使う再構成もこの接触点では積分次数に対して不安定であり、証明用には使えない。lcbinintの再構成は同じ一様光源engineを共有するため、完全独立なbinary参照でもない。

公式VBMの巨大な接触点外れ値と丸め感度はcase117_disagreement_20261019/REPORT.mdで別途確認済み。今回も残った。

## 4. lcbinint自身の精度と限界

14時刻×LD有無の28点について、値のみと値＋微分の両経路をスイープした。

| Tol=RelTol | lcbinint対autodiff-vbmの最大相対差（LC分母） | LC値収束判定 |
|---|---:|---:|
| 1e-3 | 3.4544% | 28/28 |
| 1e-5 | 0.0003405% | 28/28 |
| 1e-7 | 0.00004547% | 21/28 |

1e-7の値のみ／値＋微分の倍率差は浮動小数点丸め程度。7点の未収束はInnerAccuracyLimitedが6点、BudgetExceededが1点。有限な候補値の一致を、要求誤差を満たした証明とは呼ばない。1e-5では選択全点のvalue_convergedがtrueだが、support_certifiedとは別である。

元の1e-3の値＋微分APIから1e-5への値の変化は、選択全点で最大0.012105%（case117一様の正側接触点）。LDありの最大は約0.007178%。これも厳密誤差ではなく、同engineの設定差である。

## 方法と再現

LDの別再構成は積分の部分積分から

A_LD = [(1-c) A_U(R) + c ∫_0^1 (1-μ²) A_U(R√(1-μ²)) dμ] / (1-c/3)

を用いた。A_Uは同心の一様光源倍率。c=0.5。Gauss–Legendre 32,128,512点を比較し、一様な非レンズ倍率A_U=1を入れるとA_LD=1となる正規化を検証した。円環法は10,40,160で比較。VBMとlcbinintの一様光源engineを独立に使い、LD実装の共通原因を避けた。ただし一様光源solver自体の正しさや領域網羅性を自動的に証明するものではない。

全追試は既存myenv Python、CPU0へ固定。既存ソース・nativeを変更せず、診断専用スクリプトだけ追加した。生出力、失敗フラグ、warning、コードを同ディレクトリに保存。

- sweep.py / sweep.json: 3 library × 3 tol × 両LD × 14時刻
- fused.py / fused.json: LC値＋微分経路の値
- microlux_sweep.py / microlux_sweep.json / microlux.log
- radial_identity.py / radial_identity.json: LD再構成と円環数依存
- annulus_stop.py / annulus_stop.json: 早期停止の制御実験
- microjax_contact.py / microjax_contact.json: 不成功の内部適応積分追試
- diagnostics.json: LC厳しい設定の停止理由
- provenance.json / validation.json / SHA256SUMS

既存の比較成果物は上書きしていない。今回の追試は主要差の原因を説明する局所診断であり、全時刻・全パラメータでの独立精度認証ではない。
