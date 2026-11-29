# 有限光源積分の内部費用: MicroJAX / lcbinint

今回のKB230598では、境界を用意した後の積分経路が大きな差だった。MicroJAXではそこで一般の6次方程式の根を多数の6x6固有値計算で求める。一方lcbinintは4次式の根数判定と適応区間・評価値再利用を使い、今回の安い根数判定がほぼ全探索点を処理した。数値の実測、コード上の違い、未分離の寄与を以下で区別する。

## 条件と段階別時間

直前の比較と同じ共通集合: LDなし141点、バンド別LDあり139点。微分なし、static binary、float64、CPU affinity0・OMP/BLAS1、1worker、RSS8GiB watchdog。入力・事前近似値・コンパイルは計時外、JAXを同期する。5反復の中央値。LDありは3群の同じ反復番号を合算してから中央値を取る。

| 条件 | 実装 | 境界追跡/seed生成 ms | 領域構築/半径探索 ms | その後の積分経路 ms | 全体 ms |
|---|---|---:|---:|---:|---:|
| uniform | MicroJAX | 48.804 | 1.975 | 123.320 | 174.659 |
| uniform | lcbinint | 10.150 | 3.040 | 4.453 | 17.929 |
| paper_ld | MicroJAX | 48.223 | 2.051 | 133.487 | 184.152 |
| paper_ld | lcbinint | 12.962 | 2.945 | 5.325 | 21.691 |

段階名は各実装の処理を並べたもので、同じ演算同士の一対一比較ではない。MicroJAXの最後の段階には選択経路固有の追加polar support構築・構造検証も含む。JITを分けるとfusionと中間バッファが変わるため、段階中央値の和を厳密な時間配賦とはしない。今回の和は全体と近く、主要費用の位置を識別する用途に使う。lcbinintの内部時刻は既存planning_ms/integration_msとseed区間のchronoのみで、ABIを変えるCOST_PROFILEマクロを使っていない。

MicroJAXは `_trace_state` → `_prepare_one_shot_geometry` の残り → 選択されたone-shot経路へ分割した。原関数をASTでコピーし、準備済み引数を受け取る部分だけを変え、製品ソースは変更していない。分割値の最大相対差は約1.4e-9以内、statusは全点一致。lcbinintは追加カウンタあり/なしの値が全点完全一致した。

## MicroJAX: 一般の6次根を繰り返し解く費用

`cpu/roots.py` のreal_companion_rootsは実コンパニオン行列を作りjnp.linalg.eigvalsを呼ぶ。Cartesian stripの6次level-set式等に使用される。uniform共通141点の準備済み経路はCartesian external89点、polar18点、conditioned polar34点だった。固定規則の求積位置ごとに必要な根を計算する。

診断用の一時的なin-memory wrapperでeigvalsへ渡った行列を収集し、呼出後に元の関数へ戻した。実装ファイルは変更していない。141点の1回で6x6実行列20,040個が観測され、診断実行の増光率は元の計測値と完全一致した。記録した行列を入力として固有値計算だけを再演した5反復の中央値は約88.6ms。係数生成・根のpolish・区間選択・積分・境界追跡を含まない。

これは元の175msのうち88.6msを厳密に占有したというプロファイル結果ではない。コールバックはfusion/CSEを変え得るため、観測数を未計装バイナリの物理LAPACK呼出し回数と同一とは断定しない。再演は行列をまとめた別の呼出し構成で、元の小バッチのスケジューリングとは異なる。それでも、実際に現れた一般根の数値計算自体に大きい費用があることを示す。コールバック付き実行の総時間は速度表へ使っていない。

CPU実行traceも保存したが、得られたイベントはThunkExecutorの匿名イベントで重複・入れ子がある。これらを足してLAPACKの占有時間とはしなかった。trace_uniform以下にraw artifactを保持。

## lcbinint: 安い根数判定と適応再利用

seeded_radial_frontier.hppは半径ごとの境界4次式にboundary_quartic_countを適用する。符号が十分明確な場合はinvariant_quartic_countの不変量・定符号判定で実根数を得て、曖昧な場合だけSturmへ進む。adaptive_epoch.hppはempty/full-circleの分類と既知の根数を再利用し、full-circleではFejerノードごとの4次根計算を省く。必要なarcには既存の4次根・continuationを用いる。

| 条件 | 安い不変量の根数判定 | Sturmへ進んだ判定 | 適応積分の新規評価ノード | 再利用ノード |
|---|---:|---:|---:|---:|
| uniform | 18474 | 3 | 4871 | 1118 |
| paper_ld | 18190 | 3 | 5082 | 1391 |

LDなしでは18,477回の根数判定のうち18,474回が安い判定、Sturmは3回。積分の新規評価は4,871ノード、1,118ノードを再利用した。一般の6次行列固有値問題を全ての探索点で解く形ではない。

MicroJAXの公開n_radial_nodes/work counterとlcbinintのnode_evaluationsは定義が違う。前者はrouteに応じたn_slicesやroot-solve workを詰めた値で、両者の比をそのまま同じ求積点数の倍率として使わない。raw JSONのmicro_reported_quadrature_nodesはこの公開work counterの保存名であり、厳密な共通単位の求積ノード数という意味ではない。

## 解釈と次の改善対象

今回確認した大きな差は、境界追跡の約49ms対seed生成約10msに加えて、選択後の積分経路約123ms対lcbinintの適応積分約4.5ms。各段階の定義が完全同一ではないため後者を普遍的な27倍の核性能とは呼ばない。

実装上は、固定位置での一般6次根計算の反復と、安い4次根数判定・区間分類・適応ノード再利用の違いがある。実データ行列の再演でも固有値計算だけで約89msかかり、単なるPython呼出し費用だけでは説明できない。言語、根ソルバー、積分点配置、条件分岐を個別に交換した実験は未実施なので、それぞれへ速度差の正確な割合は割り当てない。

MicroJAX側の改善候補は、積分で必要な根の求め方・個数・再利用。lcbinint側では現状seed生成が10〜13msと全体の過半を占める。今回は診断のみで、どちらの製品実装も変更していない。

## 完了・来歴

4群の段階計測とuniform141点の固有値診断を完了。profile.py、抽出した3関数、forced.cpp、build.py、実行ログ、NPZ、eig_diagnostic.json、実際の行列を保存した。既定設定・入力は直前の境界積分比較を再利用した。

この結果は当該イベント・静的パラメータの値のみの測定。全画像被覆の認証、勾配の精度検証、HMC本体の実行は今回追加していない。scientific_acceptance=falseを維持する。
