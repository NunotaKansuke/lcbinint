"""Render the optimized polar results and summarize paired measurements."""
import csv
import json
from pathlib import Path
import make_polar_adaptive_vbm_six_panel_20261014 as panel

ROOT = panel.ROOT
OUT = ROOT/'tests/diagnostics/results/recal2026/polar-speed-20261014'


def main():
    run = OUT/'arithmetic-only-full'
    manifest = json.loads((run/'manifest.json').read_text())
    summary = json.loads((run/'summary.json').read_text())
    paired = json.loads((run/'joined.json').read_text())
    changes = [abs(float(r['candidate']['magnification']) / float(r['baseline']['magnification']) - 1.0)
               for r in paired if r['candidate']['converged']=='1' and r['baseline']['converged']=='1']
    summary['maximum_accepted_relative_magnification_change'] = max(changes)
    summary['angular_columns_equal_conditions'] = sum(r['baseline']['columns']==r['candidate']['columns'] for r in paired)
    (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    del paired
    if summary['inputs']!=7216 or summary['conditions']!=14432:
        raise RuntimeError('full benchmark is incomplete')
    if summary['new_reference_disagreements']:
        raise RuntimeError('new reference disagreements require review before accepting this candidate')
    validation = json.loads((OUT/'arithmetic-only/independent-validation.json').read_text())
    api = json.loads((OUT/'arithmetic-only/api-check.json').read_text())
    fixed = json.loads((OUT/'fixed-regression.json').read_text())
    polynomial = json.loads((OUT/'polynomial-audit.json').read_text())
    if validation['summary']['false_accepts'] or validation['summary']['contract_failures'] or api['failures'] or fixed['magnification_bit_mismatches'] or polynomial['failures']:
        raise RuntimeError('a required numerical validation failed')
    for name, digest in manifest['source_files'].items():
        if panel.sha256(ROOT/name)!=digest:
            raise RuntimeError(f'benchmarked source no longer matches {name}')
    with (run/'candidate.tsv').open() as stream:
        raw = list(csv.DictReader(stream,delimiter='\t'))
    (run/'raw.tsv').write_bytes((run/'candidate.tsv').read_bytes())
    measurement=dict(
        input_sha256=panel.sha256(panel.INPUTS),
        runner_source_sha256=panel.sha256(panel.RUNNER_SOURCE),
        runner_sha256=manifest['candidate_sha256'],
        adaptive_polar_source_sha256=manifest['source_sha256'],
        finite_source_source_sha256=manifest['source_files']['src/lcbinint/magnification/finite_source_magnifier.cpp'],
        probe_header_sha256=panel.sha256(ROOT/'src/lcbinint/magnification/probe_diagnostics.hpp'),
        lightcurve_library_sha256=panel.sha256(ROOT/'build-adaptive-production/liblcbinint_lightcurve.a'),
        magnification_library_sha256=panel.sha256(ROOT/'build-adaptive-production/liblcbinint_magnification.a'),
        compiler_command=manifest['compiler_command'],host='rogue1',rows=len(raw),elapsed_seconds=summary['seconds'],
        timing=manifest['timing']+'; centre images and caustic construction outside timing; adaptive polar support, corrected limb roots, integration, error estimation and refinement inside timing',
    )
    (run/'measurement.json').write_text(json.dumps(measurement,indent=2)+'\n')
    panel.RUN=run
    panel.ARTIFACT=ROOT/'figures/recal2026/polar-speed-vbm-six-panel-20261014'
    panel.ALGORITHM_NAME='optimized adaptive polar kernel (radial bins=4, angular panel ratio=64)'
    panel.render(panel.read_inputs(),raw,measurement)
    artifact=panel.ARTIFACT
    lines=['# Polar speed optimization — 2026-10-14','',
        'Paired baseline/candidate measurements use the same 7,216 inputs and two requested relative targets. Both executables run on CPU0 with one thread, one warm call per target and three timed calls (median); execution order alternates across 32-input shards. Center image roots and initial caustic construction are outside timing. No reference is supplied to the integration controller.','',
        '| profile | requested relative target | conditions | median baseline / candidate | candidate median ms | median baseline / candidate angular columns | new saved-reference disagreements |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g in summary['groups']:
        lines.append(f"|{g['profile']}|{g['target']:g}|{g['conditions']}|{g['median_baseline_over_candidate']:.3f}|{g['median_candidate_ms']:.4f}|{g['median_column_ratio']:.3f}|{g['candidate_reference_disagreements']-g['baseline_reference_disagreements']}|")
    lines += ['',
        'Changes: derivative-root recursion and radial cuts use bounded stack storage instead of repeatedly allocated vectors. Binary lens sextic coefficients use a compact real expression with geometry terms shared by every angle; the actual rounded direction norm is retained. Physical limb-root boundary correction, original refinement/error-estimation rules and requested tolerances remain active. The error estimates are empirical, not certified bounds.','',
        'The allocation-only variant matched all 780 sampled magnifications and indicators bit for bit and supplied most of the initial gain. A convergence-based relaxation of smooth/tip error indicators reduced angular columns by about 3–6%, but failed the full-corpus check at IDs1717 (linear LD, target1e-4) and5099 (uniform, target1e-3). It was rejected; its measured artifacts remain in `final-full/`. The accepted candidate accelerates memory and polynomial arithmetic with the original stopping criteria. Broad excess accuracy was insufficient evidence that an across-the-board coarser stopping rule was safe.','',
        f"In the accepted full matrix, all {summary['angular_columns_equal_conditions']}/{summary['conditions']} conditions used the same number of angular columns as the baseline. The maximum relative magnification change among mutually accepted conditions was {summary['maximum_accepted_relative_magnification_change']:.3g}. The measured speed gain therefore comes from cheaper per-column computation rather than reduced resolution.",'',
        f"Independent validation: {validation['summary']['conditions']} conditions, {validation['summary']['uncertain_reference_conditions']} unresolved reference conditions, zero accepted target violations against the validated references, zero API error-contract failures and zero numerical exceptions. The independent single-lens/symmetry/configuration suite passed {len(api['checks'])} checks. All {fixed['conditions']} fixed-polar regression magnifications matched the preserved baseline bit for bit. The compact coefficient formula passed {polynomial['samples']} independent complex-expansion comparisons (maximum scaled coefficient difference {polynomial['maximum_scaled_coefficient_difference']:.3g}).",'',
        'Three 1e-4 acceptance disagreements against the historical VBM values remain counted in the full matrix; this optimization does not resolve them. A bounded fresh-VBM recheck showed source row1361 is sensitive to solver state/reference construction, row1366 at 1e-8 timed out, and row3486 retained a stable discrepancy. Those concerns must remain visible; neither a steady native value nor a successful benchmark establishes mathematical accuracy. Five map-budget conditions remain unaccepted.','',
        'Artifacts: `arithmetic-only-full/{baseline.tsv,candidate.tsv,joined.json,summary.json,manifest.json}`; independent references and API checks under `arithmetic-only/`; `fixed-regression.json`, `polynomial-audit.json`, `reference-rechecks.json`. The new VBM six-panel figures retain historical VBM timing as the comparator, while the speed table here uses newly paired baseline/candidate measurements.','',
        'Reproduce with `cmake --build build-adaptive-production -j2`, then `python tests/diagnostics/recal2026/polar_speed_optimization.py --name NEW_RUN_NAME --full`. Run `polar_speed_validation.py --name NEW_RUN_NAME` and the independent API checks with `POLAR_CHECK_OUTPUT_DIR` pointing at that result directory. Render the saved accepted final measurement with `python tests/diagnostics/recal2026/polar_speed_report.py`.','',
        '`certified=false`, `complete_error_model=false`. Source changes are uncommitted; production default routing is unchanged.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    figure_report=artifact/'REPORT.md'
    figure_report.write_text(figure_report.read_text().replace(
        'python tests/diagnostics/recal2026/make_polar_adaptive_vbm_six_panel_20261014.py',
        'python tests/diagnostics/recal2026/polar_speed_report.py'))
    provenance_path=artifact/'provenance.json'
    provenance=json.loads(provenance_path.read_text())
    provenance['source_files']=manifest['source_files']
    provenance['paired_speed_report']=str((OUT/'REPORT.md').relative_to(ROOT))
    provenance['paired_benchmark_summary']=summary
    provenance['artifact_sha256'][str(figure_report.relative_to(ROOT))]=panel.sha256(figure_report)
    provenance['artifact_sha256'][str((OUT/'REPORT.md').relative_to(ROOT))]=panel.sha256(OUT/'REPORT.md')
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    print('paired speed report and updated six-panel figures generated',flush=True)


if __name__=='__main__':
    main()
