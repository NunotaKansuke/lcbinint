"""Close out the bounded polar error-estimator investigation."""
import difflib,hashlib,json
from pathlib import Path
from polar_estimator_small_audit import ROOT,OUT

def read(path):return json.loads(path.read_text())
def main():
    baseline=read(OUT/'baseline.json');selected=read(OUT/'selected-final.json')
    timing=read(OUT/'parent-boole/timing.json');restored=read(OUT/'restoration-check.json')
    validation=read(ROOT/'tests/diagnostics/results/recal2026/polar-speed-20261014/estimator-parent-boole-validation/independent-validation.json')
    regression=read(ROOT/'tests/diagnostics/results/recal2026/polar-quadrature-rework/estimator-parent-boole-regression/validation.json')
    fresh=read(ROOT/'tests/diagnostics/results/recal2026/polar-quadrature-rework/estimator-parent-boole-fresh-small/validation.json')
    api=read(OUT/'selected-api/api-check.json')
    source=ROOT/'src/lcbinint/magnification/adaptive_polar_impl.inc'
    assert restored['source_matches_tested'] and restored['native_matches_tested']
    assert selected['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    assert selected['source_sha256']==validation['source_sha256']==fresh['source_sha256']
    assert all(r['passed'] for r in api['checks'])
    assert not validation['summary']['false_accepts'] and not regression['summary']['false_accepts'] and not fresh['summary']['false_accepts']
    lines=['# Polar誤差推定の少数LDケース調査','',
        '目標は線形LD・相対要求1e-3でVBMを上回ること。今回は少数ケースで過大推定の原因を切り分けた。安全に残せた変更は約7.5%の速度改善で、目標は未達。CALIBRATED=false、certified=false、complete_error_model=false。','',
        '## 調べた入力と比較','',
        '既存の独立refinementを通ったLD172入力からseed202610140611で48入力を固定。c=0.25が9、0.5が15、0.75が12、1が12。元の6パネル全件コホートとは異なるので、速度比をその全体中央値へ外挿しない。各入力を1e-3、1e-4で評価。参照のVBM coarse/fine安定性は経験的確認であり真値の証明ではない。','',
        'CPU0・1 thread。旧polar/候補polarは8入力ごとに順番を交互にし、各要求でwarmup1回・測定3回の中央値。nativeの計時は中心像の根と初期caustic構築を除くpreplanned積分。VBMは今回のセッションで直接BinaryMagDarkをwarmup1回・測定3回し、保存済み旧速度を使わず、importとobject構築を計時外にした。VBMのPython binding call overheadは含む。VBMとnativeは別の測定ループ。','',
        '| 要求 | 旧polar / 採用版 中央値 | fresh VBM / 採用版 中央値 | 採用版ms中央値 | VBM ms中央値 | 48ケースの精度違反 |',
        '|---|---:|---:|---:|---:|---:|']
    for g in timing['groups']:
        lines.append(f"|{g['target']:g}|{g['median_previous_over_candidate']:.4f}|{g['median_vbm_over_candidate']:.4f}|{g['candidate_ms']:.4f}|{g['vbm_ms']:.4f}|{g['candidate_false_accepts']}|")
    lines += ['', '速度比はケース別の時間比の中央値。中央値時間同士の比ではない。1e-3のVBM/採用版は約0.209で、この48ケースではVBMにまだ約4.8倍の差がある。','',
        '## 原因と採用した修正','',
        '旧版の1e-3・48LDケースでは、推定誤差の平均構成がfold補正panel約67%、smooth約20%、radial約0.5%。既存173LD検証入力でも141入力でfold補正項が支配的だった。','',
        '1. 既知の単一fold成分を解析的に積分した後にも、run数が変わると残差のh×変動幅を誤差へ加えていた。この項は背景の一次関数にも非ゼロの誤差を課す。analytic-range-counterexample.jsonの残差1+3phi・幅0.01では、積分値0.01015は厳密に一致し、quadrature defect=0なのに、この項は0.0003。補正済みfoldの残差に限ってこの項を外した。物理的run数の整合、contact位置の不確かさ、探索witness、親子の積分差、複雑なcontactでのfallbackを保持した。','',
        '2. smooth panelの返す値はSimpson補正後のBoole積分だが、誤差は補正前Simpsonの差を使っていた。すでに細分化した親子が同じrun数で、旧差分が収縮している時だけ、子のBoole積分と親の四次補間を各半区間で積分した値を比較する。両半区間の差は絶対値で保持し、安全係数64、独立witnessの誤差floor、丸めfloorを残す。追加の列評価は発生しない。初期panelと境界panelにはこの緩和を使わない。','',
        '採用版の1e-3で実測参照差/要求精度の中央値は約0.0121（旧版約0.00555）。まだ要求より約82倍小さい中央値であり、過精度の問題を全面的に解決したとは言えない。','',
        '## 不採用の試行','',
        '- 境界残差の変動幅削除だけでは、再測定で1e-3約5.4%、1e-4約9.2%改善。採用版はこの修正に親子Boole比較を加えたもの。',
        '- 初めから9点の入れ子Booleでsmooth/foldの誤差を下げる案は、1e-3で旧版/候補約0.771と遅くなり、1e-4でconfirmation-75-0.75を過小推定。参照7.576215796507455に対し候補7.57282635456399、相対差4.47379e-4、推定8.40146e-5で受理した。旧版と採用版は要求内。この入力・source・native・runnerをnested-boole/とnested-boole.jsonに保持。',
        '- 1e-3のradialをGauss3/Kronrod7にしてradial予算を増やす案は48入力で要求内だったが、再分割が増え旧版/候補約0.929と悪化。radial-gk7/を保持し、採用版は元のGauss7/Kronrod15を使う。','',
        '## 採用版の確認範囲','',
        '- 少数LD行列: 48入力×2要求、96条件、全受理・参照との要求違反0。',
        '- 既存独立refinement検証: 798条件全受理、確定参照795条件の要求違反0。未確定3条件を保持。',
        '- 既知contact反例を含む回帰: 288条件、全参照valid・全受理・違反0。',
        '- 調整に使わなかったseed202610140612の新規12形状: c=0/.75/1と要求1e-3/1e-4/1e-5の108条件、全参照valid・全受理・違反0。',
        '- API/単一lens/reflection/予算: 34項目、失敗0。',
        '- 不採用版から戻した後の96条件は、採用候補時とmagnification/indicatorが全件bit一致。source/nativeのhashも一致。','',
        '## 次に残る作業','',
        '1e-3の目標はまだ未達。採用版でも誤差構成の約55%は補正fold panelに残る。次はこの項のquadrature defect、contact位置、探索witness、親子差を実際の局所積分誤差と分けて確認する必要がある。この実装の9点試行では推定誤差が実測参照差を下回った。局所的な角度サンプリングとcontactのfallbackのどちらが主因かまでは切り分けていない。安全係数を一律に下げる根拠は得ていない。','',
        'このturnでは全件ベンチ/6パネル図を再生成していない。以前の図は以前のsource snapshotによる計測。今回の数値をその図へ混ぜない。','',
        '## 保存・再現','',
        '- matrix.json/input.tsv: 固定48入力と参照。baseline-source/、baseline-native.so、baseline-runner: 修正前。',
        '- parent-boole/timing.json: 採用版のペア時間、native raw、fresh VBM値。selected-source/とselected-final.json: 現在の実装とnative。',
        '- selected-change.diff: この調査前のdirty sourceから今回追加した差分。',
        '- polar_estimator_small_audit.py、polar_estimator_small_timing.py、polar_estimator_small_report.py: 数値評価、計時、報告生成。',
        '- buildは既存build-adaptive-production。TMPDIRは同build/task-tmp。Git branch/HEADはfeature/boundary-error-and-discriminant-support / 285ce8e4。commit/pushは未実施。','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    before=(OUT/'baseline-source/adaptive_polar_impl.inc').read_text().splitlines(True)
    (OUT/'selected-change.diff').write_text(''.join(difflib.unified_diff(before,source.read_text().splitlines(True),fromfile='baseline/adaptive_polar_impl.inc',tofile='selected/adaptive_polar_impl.inc')))
    payload=dict(status='bounded_investigation_complete_target_not_met',CALIBRATED=False,certified=False,
        complete_error_model=False,source_sha256=selected['source_sha256'],native_sha256=selected['native_sha256'],
        timing=timing['groups'],small=selected['groups'],validation=validation['summary'],regression=regression['summary'],
        fresh_holdout=fresh['summary'],api_checks=len(api['checks']),api_failures=sum(not r['passed'] for r in api['checks']),
        restoration=restored,
        artifact_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            OUT/'matrix.json',OUT/'input.tsv',OUT/'baseline.json',OUT/'selected-final.json',
            OUT/'parent-boole/timing.json',OUT/'fresh-vbm.json',OUT/'nested-boole/source.inc',
            OUT/'nested-boole.json',OUT/'radial-gk7/source.inc',OUT/'radial-gk7.json',
            OUT/'selected-source/adaptive_polar_impl.inc',OUT/'selected-source/native.so',
            OUT/'selected-change.diff',OUT/'REPORT.md',Path(__file__),
            ROOT/'tests/diagnostics/recal2026/polar_estimator_small_audit.py',
            ROOT/'tests/diagnostics/recal2026/polar_estimator_small_timing.py']})
    (OUT/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    handoff=ROOT/'tests/diagnostics/recal2026/HANDOFF_polar_estimator_small_20261014.md'
    handoff.write_text('# Polar LD 1e-3の少数誤差推定調査\n\n目標は未達。採用版は境界残差の不要な変動幅誤差を削除し、収縮を確認したsmooth親子Boole差で誤差を補正。LD48入力で旧版/今回中央値1.075、fresh VBM/今回0.209。新規12形状108条件を含む検証で確定参照への違反0。詳細・不採用の反例・source/native hashは`../results/recal2026/polar-estimator-small-20261014/REPORT.md`とsummary.json。commit/push未実施。CALIBRATED=false。\n')
    print(json.dumps({k:v for k,v in payload.items() if k not in ('small','validation','regression','fresh_holdout','restoration')},indent=2))

if __name__=='__main__':main()
