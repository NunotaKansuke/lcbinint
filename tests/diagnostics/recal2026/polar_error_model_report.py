"""Report accepted radial work and rejected angular error-model experiments."""
import csv
import json
from pathlib import Path
import make_polar_adaptive_vbm_six_panel_20261014 as panel
from polar_error_budget_audit import audit

ROOT=panel.ROOT
OUT=ROOT/'tests/diagnostics/results/recal2026/polar-quadrature-rework'
SPEED=ROOT/'tests/diagnostics/results/recal2026/polar-speed-20261014'
RUN=SPEED/'selected-hybrid-full'


def main():
    manifest=json.loads((RUN/'manifest.json').read_text())
    summary=json.loads((RUN/'summary.json').read_text())
    paired=json.loads((RUN/'joined.json').read_text())
    validation=json.loads((SPEED/'selected-hybrid-validation/independent-validation.json').read_text())
    api=json.loads((OUT/'selected-hybrid-api/api-check.json').read_text())
    regression=json.loads((OUT/'selected-hybrid-regression-fresh/validation.json').read_text())
    fresh=json.loads((OUT/'selected-hybrid-new-holdout/validation.json').read_text())
    fixed=json.loads((OUT/'fixed-regression.json').read_text())
    if summary['conditions']!=14432: raise RuntimeError('incomplete full benchmark')
    failures=dict(new_full_disagreements=summary['new_reference_disagreements'],
        new_rejections=sum(r['baseline']['converged']=='1' and r['candidate']['converged']!='1' for r in paired),
        repeated_reference_failures=validation['summary']['false_accepts'],
        regression_failures=regression['summary']['false_accepts'],
        fresh_reference_failures=fresh['summary']['false_accepts'],api_failures=api['failures'],
        fixed_mismatches=fixed['magnification_bit_mismatches'])
    if any(failures.values()): raise RuntimeError(f'candidate not accepted: {failures}')
    for name,digest in manifest['source_files'].items():
        if panel.sha256(ROOT/name)!=digest: raise RuntimeError(f'source changed: {name}')
    budget=dict(baseline=audit(paired,'baseline'),candidate=audit(paired,'candidate'),
        reference='Saved VBM; all accepted conditions retained, including existing unresolved reference disagreements.')
    (RUN/'error-budget-audit.json').write_text(json.dumps(budget,indent=2)+'\n')
    with (RUN/'candidate.tsv').open() as stream: raw=list(csv.DictReader(stream,delimiter='\t'))
    (RUN/'raw.tsv').write_bytes((RUN/'candidate.tsv').read_bytes())
    measurement=dict(initial_radial_bins=4,initial_angular_panel_ratio=64,map_budget=1000000,
        input_sha256=panel.sha256(panel.INPUTS),runner_source_sha256=panel.sha256(panel.RUNNER_SOURCE),
        runner_sha256=manifest['candidate_sha256'],source_files=manifest['source_files'],
        adaptive_polar_source_sha256=manifest['source_sha256'],
        finite_source_source_sha256=manifest['source_files']['src/lcbinint/magnification/finite_source_magnifier.cpp'],
        probe_header_sha256=manifest['source_files']['src/lcbinint/magnification/probe_diagnostics.hpp'],
        lightcurve_library_sha256=panel.sha256(ROOT/'build-adaptive-production/liblcbinint_lightcurve.a'),
        magnification_library_sha256=panel.sha256(ROOT/'build-adaptive-production/liblcbinint_magnification.a'),
        compiler_command=manifest['compiler_command'],
        cpu_affinity=[0],threads=1,host='rogue1',rows=len(raw),elapsed_seconds=summary['seconds'],
        timing=manifest['timing']+'; excludes centre-image solves and initial caustic construction',
        algorithm_details='Four radial discovery bins, initial angular panel ratio 64. The existing conservative angular controller, centre-seed and topology guards, solved physical source-limb roots and exact uniform radial primitive remain. Linear limb darkening uses endpoint-smoothed embedded Gauss-7/Kronrod-15 radial quadrature; after discovery consumes at least one eighth of the map budget, the validated retained Simpson rule preserves the lower per-column cost. Error estimates are empirical, not certified.',
        certified=False,complete_error_model=False)
    (RUN/'measurement.json').write_text(json.dumps(measurement,indent=2)+'\n')
    panel.RUN=RUN;panel.ARTIFACT=ROOT/'figures/recal2026/polar-radial-hybrid-vbm-six-panel'
    panel.ALGORITHM_NAME='adaptive polar with radial quadrature selection (radial bins=4, angular panel ratio=64)'
    panel.render(panel.read_inputs(),raw,measurement)
    lines=['# Polarの誤差推定・適応積分の再検討','',
        '## 結論','',
        '角度方向の過大推定を確認した。次数を合わせた誤差推定、角度端点の変数変換、探索済み画像の代表列を使う検証などを実装したが、精度違反または追加コストのため、角度モデルは採用しなかった。安全側の既存角度制御を残し、半径方向のGauss–Kronrod積分と診断・未達状態の改善を選択した。**角度方向の過大推定と1e-3での大幅高速化は未解決。**', '',
        '## 同一条件での速度・精度','',
        '基準は前回採用した算術最適化版。CPU0・1 thread、各要求精度でwarmup 1回＋測定3回の中央値、32入力単位で実行順を交互にした。中心像・初期caustic構築は計時外。図のVBM時間と参照値は保存済みデータ。', '',
        '| Profile | 要求精度 | 条件数 | 基準時間 / 今回時間 中央値 | 今回時間 ms 中央値 | 保存参照との精度不一致 | 未達 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g in summary['groups']:
        lines.append(f"| {g['profile']} | {g['target']:.0e} | {g['conditions']} | {g['median_baseline_over_candidate']:.3f} | {g['median_candidate_ms']:.4f} | {g['candidate_reference_disagreements']} | {g['candidate_rejected']} |")
    lines += ['', '## 推定誤差と保存参照からのズレ','',
        '保存VBM値との差は厳密な真の誤差ではない。既存の不一致を除外せず、受理条件をすべて集計した。推定値は絶対magnification誤差なので、相対量にはmagnificationで割ってから比較した。', '',
        '| Profile | 要求精度 | 基準 推定 / 実測 中央値 | 今回 推定 / 実測 中央値 | 今回 実測 / 要求 中央値 | 今回 実測 / 要求 p95 |',
        '|---|---:|---:|---:|---:|---:|']
    for b,c in zip(budget['baseline'],budget['candidate']):
        lines.append(f"| {c['profile']} | {c['target']:.0e} | {b['indicated_over_actual']['median']:.2f} | {c['indicated_over_actual']['median']:.2f} | {c['actual_over_target']['median']:.4f} | {c['actual_over_target']['p95']:.4f} |")
    lines += ['', '## 採用した変更','',
        '- 半径方向のsin²変換後のLD積分を、Gauss-7 / Kronrod-15の組に変更。積分値の差、区間内の変動、丸め誤差floorから局所誤差を推定し、同じ要求予算で適応細分化する。',
        '- GK15を無条件に適用すると、初期探索が重い高倍率条件で15点/区間のコストが増え、12条件が新たにmap budgetへ到達した。初期探索が予算の1/8以上なら、同じ精度条件を使う既存radial Simpsonを選ぶ方式に変更した。精度条件の引き下げやcase IDによる分岐はない。',
        '- 一様光源のr dr primitive、物理的source limb根、境界根の不確かさ、角度方向の64倍Simpson defect・位相的変化・中心像の判定を維持。要求精度そのものを緩めていない。',
        '- 角度パネルをsmooth / topology / seed guardの種類に分ける診断を追加。これはパネルの分類であり、各物理誤差項の厳密な独立分解ではない。',
        '- 上流で明示polarが実行されなかった場合は、例外で終了せず、route_not_executed・未受理・推定誤差∞を返す。有限の誤差を捏造しない。', '',
        '## 根本から試した角度モデル','',
        '- 現行は補正後のBoole積分値を返すのに、補正前Simpsonの低次差を64倍している。誤差の次数の不一致と、画像のbirth/deathで使う角度幅×flux変動の保守的判定が、余分な細分化の原因になっている。',
        '- 補正後の親子差だけを使う案は、独立参照行列で3件の過小推定を発生させた。見かけの収束だけでは受理できない。',
        '- Booleと別配置のGauss評価、角度端点の探索とsin²変換、一定背景の解析積分を実装。ratio 256の全14,432条件では1132・3107・5026、ratio 64でも4344・6607に新たな精度違反が出たため棄却した。',
        '- 背景を引いて解析積分で戻す場合、背景の誤差は両者の係数差にだけ掛かる。その相関を無視して区間全体の誤差を足した過大推定も修正した。',
        '- Gaussを高次化しても残った4344では、初期探索が見つけていた画像の膨らみを、中心像だけの判定が捨てていた。探索済みの代表列と角度補間を照合し、変数変換後もその列を確認する実装で、要求1e-3のズレを1.66e-3から1.28e-4へ改善した。',
        '- ただし最終witness案の392入力の同条件比較では全4群が遅くなった。最終witness案について全コーパスの精度受理は実施しておらず、速度不採用として保存。',
        '- 安全にさらに速くするには、角度のcontact・枝の出現消滅・画像の膨らみを、少数点の一致から推測する方式を越えて扱う必要がある。全体の安全係数や停止予算を小さくする方法は採用しない。', '',
        '## 検証と限界','',
        f"- 既存参照行列: {validation['summary']['conditions']}条件、{validation['summary']['accepted']}受理、新規精度違反・contract違反なし。参照不確定{validation['summary']['uncertain_reference_conditions']}条件を保持。",
        f"- この作業中に生成した参照を使う再検証: {regression['summary']['conditions']}条件、{regression['summary']['accepted']}受理、精度違反0。9条件は上流がpolarを実行せず、未受理として保持。",
        f"- 最終source固定後の新規holdout: seed={fresh['seed']}、{fresh['summary']['conditions']}条件、{fresh['summary']['validated_reference_conditions']}条件で参照安定、{fresh['summary']['accepted']}受理、精度違反{fresh['summary']['false_accepts']}。参照の各精度を別プロセスで実行し、各5秒以内に限定。",
        f"- 解析解・API・既知失敗例: {len(api['checks'])}項目、失敗{api['failures']}。",
        f"- 固定polar 32/64: {fixed['conditions']}値、bit不一致{fixed['magnification_bit_mismatches']}。",
        '- 保存参照との既存の不一致1361・1366・3486は解決していない。参照の状態依存性とnativeの精度floorを区別する作業が残る。',
        '- certified=false / complete_error_model=falseを維持。新規holdoutでの成功は全面的な誤差証明ではない。',
        '- 通常light-curveのdefault routingは変更なし。commit・push・mergeは実施していない。', '',
        '## 再現用保存先','',
        f'- 採用候補の全paired raw data・source snapshot・manifest・error audit: `{RUN.relative_to(ROOT)}`。',
        f'- 更新した4組の6-panel PNG/PDF・local inputs: `{panel.ARTIFACT.relative_to(ROOT)}`。',
        '- 不採用の最終角度witnessモデル: `rejected-angular-witness/`にsource・binding・header・compiled extension・hashを保存。',
        '- 各途中案のraw data、精度違反、参照、未達条件は削除していない。', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    figure_report=panel.ARTIFACT/'REPORT.md'
    figure_report.write_text(figure_report.read_text().replace(
        'python tests/diagnostics/recal2026/make_polar_adaptive_vbm_six_panel_20261014.py',
        'python tests/diagnostics/recal2026/polar_error_model_report.py'))
    provenance_path=panel.ARTIFACT/'provenance.json'
    provenance=json.loads(provenance_path.read_text())
    provenance['source_files']=manifest['source_files']
    provenance['report_script_sha256']=panel.sha256(Path(__file__))
    provenance['paired_benchmark_summary']=summary
    provenance['paired_speed_report']=str((OUT/'REPORT.md').relative_to(ROOT))
    provenance['artifact_sha256'][str(figure_report.relative_to(ROOT))]=panel.sha256(figure_report)
    provenance['artifact_sha256'][str((OUT/'REPORT.md').relative_to(ROOT))]=panel.sha256(OUT/'REPORT.md')
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    (OUT/'acceptance.json').write_text(json.dumps(dict(state='radial_change_validated_pending_visual_review',
        angular_error_rework='not_accepted; accuracy and performance experiments preserved',
        full_conditions=summary['conditions'],validation=validation['summary'],fresh=fresh['summary'],
        source_files=manifest['source_files'],certified=False,complete_error_model=False),indent=2)+'\n')
    print(OUT/'REPORT.md')


if __name__=='__main__': main()
