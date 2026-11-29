# Polar 適応積分の完成度改善 — 2026-10-14

最終ビルドで266 profile-specific入力×3相対誤差目標、計798条件を受理。独立参照を確認できた795条件では要求精度を超えた受理0件、実誤差がindicatorを超えた条件0件。独立参照未解決の1入力・3条件は精度成功数から除外した。実装を固定した後の別seed32配置×2 profiles×3 targets、192条件も全受理・誤受理0。

作業ブランチは `feature/boundary-error-and-discriminant-support`、基点 `285ce8e4`。作業ツリーは未コミット、push・masterへのマージはしていない。既定routeと固定polarの設定はそのまま。固定polar32/64の424保存出力は変更前と一致した。

## 実装で直したこと

- 相対toleranceの受理予算を最終fluxに追従させた。`requested_error_budget`を返す。正のrelative toleranceがabsolute toleranceに優先する。
- 最大深さに達した区間の縮められない誤差を集計し、これだけで目標を超える場合はresolution limitで止める。無関係な区間を細分化してmap budgetを使い切ることを避けた。
- 境界分岐のindicatorは区間内fluxの変動幅×角度幅を使う。重なる別像の一定fluxを分岐誤差に足さない。角度上限は16へ拡張した。半径上限10、map上限1,000,000。
- 初期積分点が細い像をすべて外した場合も、種点のflux/角度幅から局所分割を続ける。積分値0を理由に粗いcut-cell回答を返す経路を解消した。
- 円周を均等な角度区間で閉じて反射非対称を解消。明示adaptive polarを点光源早期終了が迂回しないようにした。tangent supportの保守的floorをcontrollerの誤差と受理状態にも反映。
- supportが未解決の場合だけ、既存4方向のprobeを近いoffsetへ延長し、必要時だけcaustic polylineも細分化する。実画像数3/5を観測してstraddleを確認する。数値flux同士の一致でsupportを認定しない。ID3616は大光源内の小causticで、近いprobeにより解決した。
- 境界処理は角度ごとに実limb根を解く方式。Uniformは正確なr dr積分、linear LDはsin²変数変換後の局所適応を保持。半径4ビン、角度比64から開始し、発見には既存比4を使う。

元のmap budget停止4件は100万写像から約1.4万〜3.9万写像で受理できるようになった。元の未受理6条件はすべて解消した。

## 検証と残る範囲

[最新レポート](../results/recal2026/polar-maturity-20261014/REPORT.md)、同ディレクトリの `summary.json`, `annotated-validation.json`, `provenance.json` を参照。API/physics検査30件は全通過。native result/controllerの誤差・受理・深さ契約も一致。公開API比較96行は例外0。

目標relative1e-3/1e-4/1e-5を調べた。新規配置はs=.6..2.5、q=1e-4..1、rho=1e-3..10^-0.5、c=0/.25/.75/1を含む。元入力のUniform/linear c=.5も含む。binary Uniform/linear LDが対象。`certified=false`, `complete_error_model=false`。経験的indicatorの検証であり、全parameter・全toleranceでの数学的上界ではない。

ID1868 linear LDはVBM Darkの設定間差が残り、別のUniform面積layer-cake積分も30秒の参照予算に達した。3条件は精度成功数から除外。VBM Darkの初期参照に不一致があった他3入力はlayer-cakeで確認した。さらにID1141/1143はVBM Dark自体が設定間で安定していても別のLD積分とは約7.6e-6相対的に異なり、今回のpolarは別参照と数e-9で一致した。参照の安定性と正確さは区別する。元参照・更新参照・未解決を全て保存した。

高Aの対応した公開API比較ではCartesian8/polar時間比は約10倍。低・中Aを含む新規配置ではCartesianが速い層が残り、VBMも速い。自動routeへの昇格はしていない。次はこの固定実装で広いspeed/accuracy benchmarkへ進める段階。接触極限、さらに小さいq、非常に厳しいtolerance、非linear LD、triple lensの保証は追加作業。

## 再現

既存の `build-adaptive-production` と `/home/nunota/.miniconda3/envs/myenv/bin/python` を使う。全出力はrepo内。CPU0、OMP/BLAS各1thread。compile commandとsource/build/input hashesは `provenance.json` にある。

1. `cmake --build build-adaptive-production -j2`
2. `polar_maturity_validation.py`（入力とbuild一致時のみnative結果をresume。build変更時は旧結果を保持しnativeを再計算。参照は再利用）
3. `POLAR_CHECK_OUTPUT_DIR=tests/diagnostics/results/recal2026/polar-maturity-20261014` を指定して `polar_local_adaptive_check.py`
4. `polar_reference_refinement.py`、続いて `polar_reference_refinement.py --ids 1141 1143`
5. native paired runnerを旧開発/新規入力TSVで実行し、この新出力ディレクトリへ保存
6. 同じ `POLAR_CHECK_OUTPUT_DIR` で `polar_adaptive_api_comparison.py`
7. `polar_maturity_report.py`

旧 `polar-local-adaptive-20261014` と試行 `validation-*.json`, `baseline.inc` は保持した。これらを最新結果と混ぜない。
