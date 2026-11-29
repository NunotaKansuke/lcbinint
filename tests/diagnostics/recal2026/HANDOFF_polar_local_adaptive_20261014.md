# Polar 局所適応積分の引き継ぎ — 2026-10-14

## 状態

作業ブランチ `feature/boundary-error-and-discriminant-support`、基点 `285ce8e4`。実装と診断資料は作業ツリーにあり、コミット・push・master へのマージはしていない。Cartesian 側の初期設定や固定 polar の既定動作は変更していない。

## 実装

- 明示 API `binary_adaptive_polar_flux` を追加した。初期半径ビンは4、角度分割は独立して初期比64。支持領域の発見だけは既存 polar 比4の flood fill を使い、検出した radial run を局所角度分割へ渡す。既存 `polar_grid_ratio=4` の意味は変えていない。
- 各角度で実数の limb 方程式 sextic を作り、その微分の極値から全 radial branch を区切る。符号変化のある区間を bracket 付き Newton/bisection で解き、実 lens map の残差で物理的な境界位置を詰める。
- 境界補正は、セル端の補間残差を足す形ではなく、角度ごとの実境界半径を解いてその内側の積分区間を直接作る方式。Uniform は正確な annular `r dr` 積分、linear limb darkening は境界間を `sin²(theta)` 変数で積分する。根の位置不確かさも radial error に加える。新しい明示 API の経路では別個の Bennett Eq. (15) 加算 stencil は使わない。
- 角度・半径の Simpson 差分、境界根の位置誤差を別々に記録し、最大 indicator の角度区間を二分する。既評価角度列と radial quadrature を保持する。indicator 係数は経験的な安全係数で、数学的な上界ではない。
- map 上限は1,000,000、角度深さ12、LD 半径深さ10。`FiniteSourceResult` の acceptance/error/depth も同じ controller の結果に合わせた。既定 route は適応 API に切り替えていない。`certified=false`, `complete_error_model=false` を維持。

## 最終測定

[測定レポート](../results/recal2026/polar-local-adaptive-20261014/REPORT.md) と `summary.json`、`provenance.json`、native TSV、公開 API JSON に全条件・入力・コマンドを保存した。

- 106 profile-specific 入力、212 tolerance 条件を最終ソースで再測定。206受理、参照値に対する誤受理0。
- 内訳は既存開発セット118/120、新規 lens 配置88/92。
- 未受理6件は map budget 4件と `unresolved_support` 2件。全6件で保存参照との実誤差は指定 tolerance 内だったが、停止理由が残るため受理には変換していない。ID3616 は `unresolved_support` のまま。
- A_ref>=300 の12入力では、正確かつ受理された対応だけで比較。Cartesian8 / polar の幾何平均比は profile・tolerance ごとに9.18–10.22倍（各3–6対応）。公開 Python API では中央値2.73 ms (1e-3)、3.04 ms (1e-4)、Cartesian8 比9.92倍 (11対応)、8.79倍 (8対応)。これは選択した高 magnification 条件の結果。
- 低・中 magnification の新規配置では Cartesian8/polar 比が0.64–0.78の層もあり、常に速いわけではない。VBMicrolensing はこの高 magnification 公開 API 比較でも約7.3倍、3.3倍速かった。自動 route 切替や VBM 超えは主張しない。
- 独立 source-plane quadrature 等の API/physics 検査24件は全通過。公開 API/VBM 比較96行は例外0、adaptive の誤受理0。従来固定 polar32/64の保存済み240出力は変更前と一致。
- `git diff --check` は通過。Release build と比較 runner の最終ビルドも完了。

## 残る課題

誤差 indicator は選択した計212条件では誤受理0だったが、証明済み上界ではない。map budget と support seed 解決を難しい配置で改善し、別の未使用 lens 配置と許容誤差で holdout を増やす必要がある。特に ID3616 の seed support を解決できない限り、近接配置の正確さだけで受理しない。低 magnification は座標系の自動選択を追加する前に全体コストを測る。

## 再現

最終結果は `tests/diagnostics/results/recal2026/polar-local-adaptive-20261014/` にある。ビルドは `cmake --build build-adaptive-production -j2`。記録済み paired runner を CPU0・1 thread で開発/新規入力に実行し、`polar_local_adaptive_check.py`、`polar_adaptive_api_comparison.py`、最後に `polar_adaptive_report.py` を動かす。正確な runner compile command、input hashes、source hashes、timing 範囲は `provenance.json` を参照。
