# 全体コースティック構築に依存しない局所 seed 生成

ブランチ `experiment/orbital-caustic-support`、HEAD `3c6bcd8a4ec40f8e4883b50cb52374c33e7d2337`。今回の変更は未コミット。既存の dirty changes は維持。

## 変更と結果

中心像に加え、光源円盤内部へ写る臨界曲線の必要な区間から seed を生成する方式を実装し、値・微分の共通入口に接続した。全体コースティックの折れ線構築は必須の前処理から、局所探索が未解決のときだけの fallback になった。静的な詳細 geometry が既にある場合は従来の再利用を継続する。

各臨界根の連続包囲で外部を除き、内部または中心までの距離の単調性を確認できる弧から seed を作る。極値・cusp・接触・根の合流・条件不良・予算切れは拒否して既存経路へ戻す。全 root が覆われることと端点の枝対応をチェックし、中心像や固定角度の limb probe だけで済ませない。数学的根拠と具体的な微分包囲は DESIGN.md。

安全判定で既に作った同一 s/q の exact phase enclosure と image-plane root radius を共有する。moving s interval の近似 seed を無検証に受け入れない。最大192 nodeで探索を打ち切るのは費用の制御であり、精度閾値の緩和ではない。

同じ77,843行の保存 native geometry を同じ順序で評価する診断では、full caustic 構築189→72（約62%減）。この診断の並び順は通常LightCurve APIそのものではなく、構築回数をそのままAPIの時間内訳とは扱わない。

## 通常 API の実測

KB230598の77,843時刻・18データセット。視差+Kepler LOM、float64、atol=rtol=1e-3、CPU0、1スレッド。各条件5回のペア測定で順序を回転・反転。JAXコンパイル・warmup・I/Oを除き、結果を同期。尤度ではデータセットごとの線形光束係数を解き、14物理パラメータの scalar reverse gradient を評価する。changing_q では q を変えてHMCの異なる評価点も試す。

| LD | 計算 | 新版秒中央値 | 実時間ペア速度比 | cyclesペア速度比 | 新版 LOM/static cycles |
|---|---|---:|---:|---:|---:|
| uniform | value | 0.431425 | 1.1164 | 1.1322 | 1.9789 |
| uniform | likelihood_reverse | 0.870180 | 1.0705 | 1.0712 | 2.5449 |
| uniform | changing_q | 0.850649 | 1.0712 | 1.0704 | 2.5369 |
| paper_ld | value | 0.340411 | 1.1362 | 1.1228 | 2.0439 |
| paper_ld | likelihood_reverse | 0.798949 | 1.0856 | 1.0790 | 2.4875 |
| paper_ld | changing_q | 0.789153 | 1.0741 | 1.0784 | 2.4922 |

速度比は同じペアの旧/新比の中央値であり、別々の秒中央値の商ではない。CPU周波数の変動があるので、LD有無の秒数差やstaticの壁時計差から計算量の差を推測しない。staticは全ての保存値・Jacobianがビット一致し、計算量は概ね横ばい。LOMありでは値1.12〜1.14倍、尤度+勾配1.07〜1.09倍の実測改善。全ての条件・イベントに普遍的な倍率とは主張しない。

値のLOM/static費用比は約2、勾配は約2.5。勾配まで2倍以下という目標は未達。外部手法の速度比較はこのタスクでは再実行していない。

## 正しさの検査

- C++ unit_core合格。source disk 内の臨界点を持つ close/resonant/wide・相反質量比等のケースで、誤った空集合完了や円盤外seedを検査。
- thin_probeは1080条件（実軸上の端点、rhoの0.99999999倍まで近づけた既知witness等）。421条件で局所列挙完了、659条件で保守的fallback。完了時に空seedや円盤外seedはなかった。この試験だけで一般の成分網羅性を認証したとは扱わない。
- 全Python回帰・JAX検査: 554 passed, 3 skipped in 414.91s (0:06:54)
- 独立VBMの一様円盤とLD円環積分: 130条件合格。固定Gauss積分の参照側非収束をfirst-trial/accuracy-gauss-failed.logに保存し、適応積分を二つの精度で反復して既存の1e-8参照収束基準を維持。
- 新旧差が生じた時刻や既存難条件を含む独立照合の最大正規化誤差 5.99031e-05。tol=1e-9の値と独立参照の最大差 2.76801e-11。
- Jacobianが変わった全26時刻について、全14パラメータを含む3方向×4LD条件のscalar objective方向微分を検査。step sweepの最良相対誤差の最大は 0.000178073、既定の2e-3基準内。勾配は本番tol=1e-3、有限差分の値はtol=1e-9。
- 全時刻の新旧差: 値 1.94764e-11、Jacobian 8.03423e-10。全て有限。
- 通常 API の全時刻の収束、積分点のseed_support_proven、勾配有効性も検査。support_certifiedは従来どおり全点false。局所包囲の数値的受理と全像supportの数学的認証、HMCサンプラーの収束は区別する。

## 残した負の結果

初版は1024 nodeまで探索して構築189→30だったが、全体時間はほぼ横ばいだった。共有済み包囲の再利用と予算192への制限で、構築回数そのものより総費用を改善した。初版のソース/native/生の速度結果をfirst-trial/に保存。親区間や端点への近似根の受け渡し案はprobe-warm.log等に保存し、通常経路には入れていない。

## 再現資料

shared-source.jsonが検証source/nativeのハッシュ。this-task.patchは作業開始時点から今回だけの差分、working-tree.patchは追跡済みsrcのHEADからの差分。新規ヘッダを含むfinal-source/と、実際に測定したfinal-native/を保存。compare.py/worker.pyが通常API測定、verify.pyが独立・微分・回帰検査、routing.pyが通常APIの全点status確認。SHA256SUMSに成果物を記録。

| orbit | LD | methods | converged | seed flags | certified | gradient entries |
|---|---|---|---:|---:|---:|---:|
| static | uniform | {'0': 76129, '1': 1573, '7': 141} | 77843 | 141 | 0 | 77843 |
| static | paper_ld | {'0': 76129, '1': 1575, '7': 139} | 77843 | 139 | 0 | 77843 |
| kepler | uniform | {'0': 76062, '1': 1357, '7': 424} | 77843 | 424 | 0 | 77843 |
| kepler | paper_ld | {'0': 76064, '1': 1364, '7': 415} | 77843 | 415 | 0 | 77843 |
