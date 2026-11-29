# Polar geometry・continuation 引き継ぎ

ブランチfeature/boundary-error-and-discriminant-support、基点285ce8e4。既存dirty workを保持した未コミット作業。

[最新report](../results/recal2026/polar-geometry-rework/REPORT.md)とacceptance.jsonを参照。

採用は単一radial birth/deathの解析的foldモデルと残差積分、確認付きstationary/limb根の追跡、最大・最小面積とrun数の探索情報保持。角度変数変換の全体適用は精度または速度の理由で不採用。

Defaultの通常routeは変更なし。explicit adaptive polarはradial bins4、angular ratio256、angular depth18、radial depth10、map budget1M。

全14,432条件で新しい保存参照との不一致0、未受理0。既存不一致3は保持。50桁Green参照が1361と新規fresh-18 Uniformのnative値を支持。LD1366/3486と別holdout fresh-6の厳しい参照確認は未解決。CALIBRATED=false / certified=false / complete_error_model=false。

再現はreportの保存先とcompiler commandを使う。追加の改善は現在のsourceを凍結したbaselineに対して測定し、元の参照データ・失敗例・不採用の実装を上書きしない。
