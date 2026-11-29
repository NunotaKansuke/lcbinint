# 同じ観測点での有限光源積分比較

今回のKB230598の静的モデルでは、積分部分もlcbinintが速かった。全点の根計算・近似判定を除外した結果である。

## 時間

1 CPU、float64、微分なし。コンパイル・入力準備を除外し、返却値を同期した9反復の中央値。各実装の積分に必要な境界追跡、画像seed生成、幾何構築は含む。単に準備済み区間へ求積点を足すだけの時間ではない。

| 光源 | 点集合 | 点数 | lcbinint ms | MicroJAX ms | MicroJAX/lcbinint |
|---|---|---:|---:|---:|---:|
| uniform | common | 141 | 18.010 | 174.804 | 9.706 |
| uniform | union | 750 | 78.590 | 579.444 | 7.373 |
| paper_ld | common | 139 | 22.130 | 184.704 | 8.346 |
| paper_ld | union | 750 | 86.206 | 629.841 | 7.306 |

commonは両者が通常APIでも積分する観測点の共通集合。unionはどちらかが積分する集合で、今回全750点。各集合を両方の実装へ全て渡し、全点で積分を強制した。LDなし141点、LDあり139点のcommonはそれぞれMicroJAXの750点に含まれる。各実装が違う点数を計算した時間比ではない。

LDありは係数0.5281、0.614175、0.70025の3群。同じ反復番号の3群の時間を合算してから中央値を取った。別々に計測した群からの集計であり、1つの巨大JITで3群を同時評価した実測ではない。個別8条件の生時間は各JSONとresults.json。

## 実行経路

MicroJAXは同じbackend=cpuの mag_binary_cpu_one_shot_hybrid_lightcurve を使い、近似のacceptedを全てfalseとして全点を本計算へ送った。通常のprefilterで得た外側の増光率補助値は計時外で準備した。積分で必要な64点の光源境界追跡・Cartesian/polarの選択と計算は計時内。

lcbinintは既存のseeded_radial_frontier_value.hppの make_caustic_aware_binary_seeds と epoch_seeded_radial_frontier_value を直接呼ぶ診断ラッパー。source centerの根・causticを含むseed作成、適応積分を計時内に含む。外側の点源/hexadecapole selectorを呼ばない。各バッチの最初にepoch cacheをclearし、バッチ内では固定(s,q)の幾何キャッシュを通常どおり共有する。

MicroJAX側に外側の近似増光率を計時外で与える一方、lcbinint側の画像seed用の中心根は計時内。この非対称を隠さない。全観測点の事前計算を除外し、必要な積分初期化を残す比較である。より狭い、境界/seedまで全て準備済みの求積カーネルだけの比較ではない。

lcbinintの設定はatol=rtol=1e-3。MicroJAXのCPU one-shotは固定規則で、同じtolの指定ノブはない。設定と実際の値の差を両方記録する。

## 値の確認

参照は同じlcbinint積分をatol=rtol=1e-7へ厳しくした値であり、独立の厳密解ではない。

| 光源 | 集合 | lcbinint 最大相対差 | MicroJAX 最大相対差 |
|---|---|---:|---:|
| uniform | common | 2.021e-07 | 5.7982e-06 |
| uniform | union | 2.5381e-07 | 6.1468e-06 |
| paper_ld | common | 3.0425e-07 | 7.975e-06 |
| paper_ld | union | 8.769e-07 | 7.975e-06 |

全条件で値は有限、lcbinintのvalue_convergedは全点true、厳しい設定も全点true、MicroJAXのstatusは全点0。9反復の値は各実装内で完全一致した。lcbinintのcoverage_certifiedは全点falseで、全画像被覆の認証とは扱わない。MicroJAXのstatus=0も誤差保証ではない。

直接ラッパーと通常APIの既定設定での値はbitwise一致しない。最初に用いた1e-8の経路一致ゲートは最大2.02e-7で停止した。別の検証でtol=1e-3/1e-5/1e-7にすると通常経路との差が2.02e-7 / 2.29e-10 / 3.25e-11へ縮むことを確認した。この経緯をdirect_validation.jsonとresume.json、初期ログへ保存し、1e-8ゲート合格とはしない。比較は要求精度1e-3の範囲で実施した。

## 来歴と再現

benchmark.pyが入力のルートNPZからcommon/unionを作る。元の77,843点の時刻と実データモデルは前回のmicrojax_cost_breakdown_20261019_run3と共通。全時刻、値、反復時間、ノード数を各NPZに保存。forced.cpp/build.pyが既存のbuild-point-selectorの静的ライブラリをリンクする。製品コード・共有環境は変更していない。

最初のリンクは依存ライブラリ不足でロードに失敗し、別の出力先boundary_integral_comparison_20261019へ保存。最終出力先run2では3静的ライブラリをリンクした。ここでの初期parityゲート停止も保存し、明示的なresume後に8条件が完了した。

通常API全体の速度やHMC速度とは別の測定。今回の1イベント・同じ静的パラメータ点での結果で、他の(s,q,rho)や全パラメータ領域で同じ倍率とはしない。全域の科学的認定、HMC実行・受容率の検証は行っていない。
