# 連星有限光源の速度比較（2026-11-30、rogue1）

Xeon Gold 6530 の1コア（CPU 7）、GCC 11.5 Release、Python 3.10、VBMicrolensing 5.5。基準は feature/boundary-error-and-discriminant-support の fcf7f665。候補は同じソースに臨界曲線の反射、caustic 空間索引の連続配置、polar の根判定の重複計算削減を適用したもの。両ビルドの fused カーネルは同じ -O3 -march=native 設定。共有オブジェクトのハッシュと各反復の実時間は同ディレクトリの JSON に記録した。

各軌道は31時刻、物理パラメータと実行順は [bench_lightcurve.py](../../../benchmarks/holonomic/fused_gradient/bench_lightcurve.py) にある。座標は VBM、絶対許容誤差 1e-8、相対許容誤差 1e-4。計時したのは公開 LightCurve.info、LightCurve.holonomic_gradient、および VBM BinaryLightCurve。微分は t0, u0, tE, alpha, rho, q, s の7列。VBM は中心値1本と各変数を正負にずらした14本を評価する直接中心差分。物理パラメータ間の連鎖律を使った VBM の最短実装は調べていない。

各プロセスでウォームアップ1巡と計時7巡。lcbinint は基準・候補・候補・基準の順に4プロセスで実行。軌道ごとの全反復の中央値を取り、4軌道分を足した。テスト軌道は意図的に選んだため、実観測イベントの代表分布やフィット全体の所要時間は評価していない。

| 線形周辺減光係数 | 微分 | 基準 ms | 候補 ms | VBM ms | 基準 / 候補 | VBM / 候補 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | なし | 26.70 | 23.87 | 12.79 | 1.12 | 0.54 |
| 0.5 | なし | 27.81 | 25.07 | 113.57 | 1.11 | 4.53 |
| 0 | あり | 17.88 | 13.91 | 190.69 | 1.29 | 13.71 |
| 0.5 | あり | 20.74 | 16.70 | 1696.28 | 1.24 | 101.57 |

全4軌道で計算法・収束・微分有効フラグが基準と一致。増光率の変化は相対 1e-14 未満、7微分の変化は |新−旧|/max(1,|旧|) で最大 8.8e-11。より厳しい VBM (atol=1e-10, rtol=1e-7) と比較すると、全経路を通じて最大の増光率相対差は 6.0e-5。VBM 中心差分の刻みを計時時の半分にした参照に対して、各軌道・各パラメータ列の相対 L2 差は最大 0.33%（uniform）、0.55%（linear）。VBM 自身の刻み半減による最大差はそれぞれ 0.0071%、0.48%。

保存済み q–rho 入力表の一様光源行を先頭から55行おきに66配置抽出し、両周辺減光条件でも基準と候補を照合。全132入力で計算法・収束・微分有効性・seed support・停止理由・有限性は一致。規格化した最大変更差は公開 auto 増光率 4.6e-14、fused 増光率 2.5e-10、微分 3.2e-6。この追加検査は独立な精度検証ではなく変更差の検査。

近接・共鳴・広離角・トポロジー遷移を含む8配置と7種類の奇偶の位相数で基準と候補の臨界曲線と caustic を照合。枝の個数・長さが一致し、122,368座標の最大変位は 8.3e-15。native test_core、fused API の単レンズ極限・無効入力検査、45ケースの root-pair 検査が通過。Python の対象検査は133成功、1スキップ、2失敗。2失敗は変更前でも再現する Cartesian の未解像の像先端に関する収束判定。

計時の再現には各ビルドから lcbinint と _lcbinint_holonomic_fused をロードできる環境で次を実行する。出力 JSON でロード先を照合できる。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 7 python benchmarks/holonomic/fused_gradient/bench_lightcurve.py lcbinint lc.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 7 python benchmarks/holonomic/fused_gradient/bench_lightcurve.py vbm vbm.json
```
