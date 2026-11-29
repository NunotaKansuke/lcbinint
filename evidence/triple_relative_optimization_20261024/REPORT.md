# Triple algebraic: relative-tolerance optimization report

## 結果

**目標は部分達成。全ケースでの達成ではない。** 一様光源は、配置キャッシュがある惑星質量比・遠方点でVBMと同程度〜速い領域に入った。通常点の一部とコースティックを横切る点はまだ遅い。周辺減光は接触・大光源・共線配置などで有利になったが、通常点では負けるケースも残る。

LightCurve APIを使わず、3レンズ位置・正規化質量・光源位置・rhoを与える一点積分を評価した。atol=0、rtol=1e-3 / 1e-4、線形周辺減光係数u=0 / 0.5。VBMはSinglepoly、Tol=0、RelTol=rtol、uniform=MultiMag、dark=MultiMagDark(...,0)。MultiMag2や外側のpoint/hex選択は使っていない。

同じCPUへ固定、1スレッド、同じ入力。共有ホストなのでスケジューリングや周波数の揺らぎは残る。各一点を別プロセスで3回評価し、最初の呼出しをcold、後ろ2回の中央値を定常値として分けた。定常値にも毎回のサポート決定と積分を含む。キャッシュはレンズ配置のコースティック包囲と安全な像数で、光度や一点の積分結果はキャッシュしない。VBMのSetLensGeometryとこちらの座標系変換は計時外。こちらの初回コースティック構築はcold値に含む。

## 一点の定常時間

セルは **algebraic / VBM [ms]**。速度だけでなく全36条件で収束を確認。全値はsummary.csv、初回時間も同CSVに保存。

### rtol=0.001

| case | 一様光源 [ms] | 周辺減光 u=0.5 [ms] |
|---|---:|---:|
| regular | 0.303 / 0.116 | 0.415 / 0.149 |
| contact | 4.405 / 0.441 | 5.909 / 10.540 |
| large | 5.452 / 0.586 | 7.900 / 14.144 |
| asymmetric | 2.100 / 0.173 | 2.361 / 2.152 |
| planet | 0.160 / 0.164 | 0.195 / 0.149 |
| far | 0.089 / 0.162 | 0.076 / 0.159 |
| contact_rotated | 5.027 / 0.419 | 6.150 / 11.229 |
| collinear | 5.179 / 0.303 | 4.913 / 5.229 |
| symmetric | 0.175 / 0.184 | 0.222 / 0.370 |

### rtol=0.0001

| case | 一様光源 [ms] | 周辺減光 u=0.5 [ms] |
|---|---:|---:|
| regular | 0.324 / 0.209 | 0.805 / 0.184 |
| contact | 5.141 / 0.765 | 5.308 / 42.494 |
| large | 9.277 / 0.882 | 16.894 / 54.494 |
| asymmetric | 2.547 / 0.322 | 2.745 / 6.602 |
| planet | 0.217 / 0.298 | 0.254 / 0.585 |
| far | 0.110 / 0.183 | 0.165 / 0.187 |
| contact_rotated | 5.061 / 0.897 | 6.579 / 47.819 |
| collinear | 4.446 / 0.719 | 5.186 / 24.727 |
| symmetric | 0.199 / 0.242 | 0.259 / 1.948 |

## 初回の時間

rtol=1e-4、u=0。こちらの初回には配置キャッシュ構築を含む。初回は各1測定であり、定常値と区別する。

| case | cold algebraic [ms] | cold VBM [ms] |
|---|---:|---:|
| regular | 1.373 | 0.242 |
| planet | 1.072 | 0.341 |
| far | 1.061 | 0.213 |
| symmetric | 0.885 | 0.276 |

## 毎回光源位置を変えた比較

4配置×48座標=192個の異なる位置を、2許容誤差×2周辺減光で評価した計768条件。両実装とも配置ごとに基準点を1回warmupした後、48個の新しい座標を直接積分した。algebraicは768/768で収束。各条件の中央値であり、同一点だけの再利用による数字ではない。cold構築時間は別の一点表に保存。

| case / rtol | 一様光源 alg / VBM [ms] | 周辺減光 alg / VBM [ms] |
|---|---:|---:|
| regular / 0.001 | 0.297 / 0.100 | 0.358 / 0.120 |
| regular / 0.0001 | 0.307 / 0.242 | 0.847 / 0.248 |
| planet / 0.001 | 0.151 / 0.143 | 0.196 / 0.198 |
| planet / 0.0001 | 0.228 / 0.296 | 0.239 / 0.464 |
| far / 0.001 | 0.070 / 0.122 | 0.087 / 0.110 |
| far / 0.0001 | 0.091 / 0.191 | 0.112 / 0.251 |
| symmetric / 0.001 | 0.331 / 0.137 | 0.494 / 0.415 |
| symmetric / 0.0001 | 0.465 / 0.255 | 0.900 / 1.815 |

## 精度と微分の確認

- Debugの独立ヘッダテスト14/14、nativeのテスト17/17を通過。共通binary数値表の遅延初期化は、全8レベルで節点・重み・補間行列のbitwise一致を確認。
- 新経路の監査: 120点中117点でサポート計画が完成。118個の像数判定をnative point solverと照合（最大10像）、450個のquad像位置・停留条件の範囲チェック、48条件の厳格値比較を通過。拒否した点は全域経路へ戻る。
- 公開APIの36条件は、全域サポート経路のrtol=1e-8参照と照合し、最大相対差 3.48e-05。要求相対誤差と報告誤差の両方の範囲内。値のみの呼出しではパラメータ微分評価が0。
- u=0.2,1.0の追加12条件も同じ判定を通過。新しい座標での48条件（24個の厳格参照値）も通過し、最大相対差 1.85e-06。
- contact / regular / large / asymmetricの4ケースを別のGauss-Kronrod61積分で確認。サポート計画と角度根は共有するため、完全に独立な被覆の証明とは呼ばない。新経路と全域経路のサポート照合は別途行った。
- 公開APIのvbm / lcbinint両パラメータ規約について10個の解析微分を2刻みの中心差分と照合し、両方PASS。微分経路は境界の厳格再精密化を保ち、寄与を範囲で代用したサポート計画を受け付けない。
- event_box_budget=1の公開APIチェックで、新経路が予算を迂回せず未収束として返すことを確認。非有限のcritical係数も新経路を拒否する。

厳格参照はatol=0、rtol=1e-8、最大refinement=1024。通常の160回ではcontactのuniformやlargeのdarkが予算切れとなる例を保存している。要求された1e-3/1e-4の計測は160回のまま全て収束。参照の許容誤差を緩めたのではなく、参照だけ計算予算を増やした。

VBMとのずれだけで正誤は決めない。VBM値と参照との差もsummary.csvに保存した。厳格参照も有限精度と共有プリミティブの限界があり、ここでの成功は測定した範囲での検証である。

## 実装した削減

1. binaryのcaustic-tree方式を6個のcritical根へ拡張し、連続位相の包囲、像数、直前の安全なsource領域の再利用を実装。配置が変われば破棄し、近傍の新しいsourceはclearanceから像数を再利用する。
2. causticを横切らないsourceでは、source境界を像ごとに追跡して全停留点を囲う。主レンズの大きな項が厳密に消える停留条件を使い、条件の悪い逆ヤコビアンの相殺を避ける。
3. 暗い像全体の寄与が範囲で決まる場合だけ積分を省き、その中心値と誤差幅を最終値へ足す。固定の質量比閾値や無条件のpoint近似ではない。
4. 未確定の角度根だけをquadへ上げ、既に求めた根と根数を保持。境界区間が重なる値積分では共通cutを使い、残る環状領域の全誤差を計上。微分は別の厳格経路。
5. 値の角度積分は1/3点の埋込み対から始め、半径方向と角度方向の誤差を分けて必要な方だけ増やす。親と既存節点を保持。厳格要求と微分は従来の制御を維持。
6. 共通Fejer / weighted / linear表を必要なレベルだけ構築。doubleで済む局所計算をquadへ一括昇格せず、不要な多項式再構築も除いた。

物理写像だけの広域分割、単純なseed追加、緩いforward-dot置換など、遅くなった試作は採用しなかった。途中のファイルは実験記録で、最終ソースはfinal-source67.tar.gzとprovenance-final67.jsonで固定。D14の多項式・solverは実行しない。

## 残る課題

- コースティックを横切るsourceは全域Bernsteinサポートへ戻る。この準備が依然数msあり、一様光源はVBMに数倍〜十数倍遅い。binaryのcritical近傍の局所的な被覆・frontier相当をここへ入れるのが次の主課題。
- regularの周辺減光は、角度・半径積分と境界決定がまだVBMより重い。全ての周辺減光で大幅勝利、という目標は未達。
- 配置キャッシュのcold構築は別コスト。配置が毎点変わる使い方を、固定配置の定常値で速いとは主張しない。LightCurveの速度をこの一点結果から推定しない。

## 再現と成果物

- `summary.csv`, `summary.json`: 全9ケース×2誤差×2周辺減光の時間・精度・失敗状態。
- `final67-matrix/`: 生の72ジョブ、216回の計測と入力・実行ファイルhash。
- `batch67/`, `batch-summary.csv`, `batch-reference67.json`: 新しい座標での生データと厳格照合。
- `public-values-final67.json`, `ld-extremes67.json`, `public-gradient-*67.json`, `public-budget67.json`: 公開API監査。
- `strict-reference64/`, `independent-GK-final64-*.log`: 参照値。参照用binaryもhashを保存。
- `native-tests67.log`, `native-detail67.log`, `debug-tests65.log`: 最終nativeと共通ルールの検証。
- `final-source67.tar.gz`, `provenance-final67.json`: source依存閉包、HEAD、実行環境、binary/extension hash、再現コマンド。
- 設計の根拠: `docs/design/triple-algebraic-integration-plan.md`。

Comparison audit: see `../vbm_point_comparison_audit_20261024/REPORT.md` for method-separated, matched native timing, per-source strict-reference accuracy checks, and uniform/LD interleaving controls. Small historical uniform/LD timing reversals should not be interpreted from three-call measurements.
