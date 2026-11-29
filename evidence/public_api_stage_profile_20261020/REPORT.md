# 通常APIの段階別費用と根再利用の対照実験

## 結論

LOMありの現在の支配的な費用は、画像根計算と連続コースティック安全判定だった。seed用D14根分離だけを速めても全体改善が小さい理由を通常APIの実測で確認した。画像根の初期値再利用には逆効果があり、計測用コピーで再利用を止めるだけで尤度+14勾配が実時間1.13–1.19倍、cycles1.13–1.19倍になった。これはこのイベント・設定の対照実験であり、製品経路への採用・普遍的最速の主張ではない。

## 条件と計測方法

branch `experiment/orbital-caustic-support`, HEAD `3c6bcd8a4ec40f8e4883b50cb52374c33e7d2337`。既存dirty changesは保持。製品src/include/pythonは変更せず、instrumented/以下のコピーと専用packageのみ作成。baselineはbuild-point-selectorの現在の未計装native。

KB230598実データ77,843時刻・18dataset、視差+Kepler LOMとstatic、uniformとバンド別linear LD、float64、atol=rtol=1e-3。CPU0、OMP/BLAS/MKL各1計算thread、数値ジョブは逐次実行。JAX compile/warmup/I/Oを計時外とし同期。値はNumPy入力の通常LightCurve、勾配はJAX入力の同じLightCurveを通るprofile-flux尤度+14物理パラメータのreverse。JAX尤度の値だけも別に測定した。

タイマーは入れ子の子時間を引く排他的時間。共有atomic集計なのでJAX worker threadを含む。詳細測定5反復。以下は各呼出し内の割合の中央値で、タイマーなしの正確な時間配賦ではない。LOMの計測負担は値約9%、勾配約6–8%。プローブによるコード配置変化やホストのクロック変動もあり、割合は概数とする。異なる区間の秒中央値を足して全体時間としない。

## LOMありの通常API内訳

| 排他的処理群 | 値 LDなし | 値 LDあり | 尤度+勾配 LDなし | 尤度+勾配 LDあり |
|---|---:|---:|---:|---:|
|画像根・診断・画像取り出し|33.0%|31.7%|32.2%|28.4%|
|近似選択・コースティック安全判定|36.8%|38.7%|19.0%|20.7%|
|seed/support準備（安全判定を除く）|9.7%|9.6%|5.3%|5.3%|
|半径幾何・端点処理・再試行の残り|5.5%|5.2%|17.1%|16.8%|
|積分・勾配replay|3.5%|3.8%|3.1%|4.3%|
|局所Jacobianとそのdriver|0.0%|0.0%|7.0%|6.6%|
|smooth disk（子の根計算を除く）|0.0%|0.0%|2.0%|2.0%|
|API/軌道/尤度等の未計装部分|11.4%|11.0%|14.3%|15.8%|

安全判定群のうちbinary_caustic_disk_clearance自体が値29.5–31.7%、勾配15.2–16.9%。呼出しはuniform3698回、LD3701回。安全判定はseed準備内から呼ばれた分もこの群へ分類した。初期の粗い計測でseed/supportに含まれていた費用を分離している。積分の呼出し計数には同じIDの入れ子もあるため、raw callsを独立積分回数と解釈しない。

API/軌道/尤度等は未計装の差分。軌道だけの実行も保存したが、別実行の時間をここへ割り当てない。この残差を全て軌道やPython費用とは呼ばない。半径幾何群はepoch_fused_gradient/epoch_seeded_radial_frontier_valueから子の積分等を除いた残りであり、さらに内部の端点探索・edge-pair確認・再試行の分離は未実施。

## 根再利用が逆効果になる具体的な経路

JAX FFIは連星間隔sの昇順で処理してコースティック包囲を再利用する。一方、Jacobian側は同じPointSourceMagnifierを順次再利用する。複数周回/非単調な軌道の時刻をsだけで整列すると、光源位置は近傍順にならない。uniformの整列後の隣接光源距離は中央値48.215 Einstein半径、42,215/77,842組が既存predictorの0.25上限を超える。staticでは中央値0.000378、上限超え133組。

apply_binary_image_predictorは大きな光源移動でreturnするが、呼出元binary_mag0_implのcan_polish_from_cacheはroot_cache_validだけで受理する。このため予測を断念した古い根に対しても5根のNewton修正と完全性検証を試し、失敗後にcold解法へ進む。LOM uniformの勾配側では補助呼出しを含む78,265回のwarm試行のうち52,509回がcold解法へ戻った（約67%）。warm_polishだけで全体の約16%だった。全てが大きな光源移動による失敗だとはまだ因果配賦しない。

値側は入口により異なる。NumPy通常APIは中心根を再利用する一方、JAXのvalue-only FFIのalgebraic_boundary_binary_magは各時刻でPointSourceMagnifierを作る。JAXのJacobian FFIはPointSourceMagnifierを共有する。この差をソースと呼出し数の両方で確認した。

## 初期値再利用なしの対照実験

計測コピーのbinary_mag0_implだけにroot_policyを追加し、warm根修正を通らず既存cold根解法から解く。許容誤差と積分設定は変えず、既存のcold解法へ直接進む。warm側の完全性/Vieta検証をcold側へ新しく追加した実験ではない。これは制御実験であり、既定を一律coldへ変える提案ではない。

同一プロセス、タイマーOFF、交互反転順7ペア。各ペアのwarm/cold比の中央値。CPU countersは全既存threadを合算、全測定coverage valid、multiplex scale1。

| LD | 計算 | 実時間倍率 | cycles倍率 | instructions倍率 |
|---|---|---:|---:|---:|
|uniform|value|1.0283|1.0255|1.0236|
|uniform|likelihood_gradient|1.1917|1.1872|1.1219|
|paper_ld|value|1.0271|1.0273|1.0238|
|paper_ld|likelihood_gradient|1.1296|1.1307|1.0855|

## 検証と限界

- 元の未計装nativeと計測版は、増光率・尤度・14勾配・幾何を含む40保存配列でbit一致。
- cold対照との差: 増光率は最大正規化差1.38e-11、勾配2.64e-9以内。正規化はabs差/max(abs参照,1)。全出力有限。交互ペアの出力も検査。
- 製品ソース全hash不変を確認。製品コード変更がないため全回帰554件は再実行していない。前回の回帰通過を今回の新規実行として数えない。
- 独立精度認証、HMC samplerの実行・収束認証は今回行っていない。根再利用条件の製品変更時には難条件・有限差分を含む回帰が必要。

## 修正優先順位

1. 根の初期値を使う条件を、幾何キャッシュの処理順から分離する。大きな光源移動・予測画像変位ではcoldへ直行し、近い点ではwarmを残す。あるいは少数の光源位置別root cacheを持つ。性能ゲートであり、既存の根完全性・物理残差検証は残す。今回、まずcold対照で全APIへの効果を実証できた。
2. binary_caustic_disk_clearanceのmoving/exact tree内訳、generation更新・phase cover再構築を次に分離する。s区間包囲・空間witnessの再利用を検討する。ここは値時間の約30%なので優先度が高いが、包囲を省いて安全性を弱める案にはしない。
3. 勾配の半径幾何・端点・edge-pair確認等の約17%をさらに分ける。実際のquad/replayだけを支配的費用とは呼ばない。
4. seed/D14準備だけの追加最適化は上記より後にする。

## 再現とartifact

setup.py/coarse-*は最初の粗い計測。setup-detailed.pyとinstrumented/、commands.json/build logsが詳細nativeを生成する。run_all.shでdetailed/cold/baselineを逐次実行し、PROFILE_TAG=pairedでrun-paired.pyを実行。各スクリプトのCPU/thread/TMPDIR設定を維持する。analyze.pyとwrite_report.pyで集約・検査。source-hashes.json、*-metadata.json、各rows/outputs、summary.jsonに入力経路・source/native・全rawを保存。タイマー追加ソースはコピーのみで、製品ソースへのパッチはない。
