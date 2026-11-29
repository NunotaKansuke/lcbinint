"""Report retained-polar validation; keep unresolved references visible."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import subprocess
from polar_maturity_validation import OUT, ROOT, SEED

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def geometric(values):
    return math.exp(statistics.mean(math.log(x) for x in values)) if values else None

def main():
    data = json.loads((OUT/'validation.json').read_text())
    if data['native_sha256'] != digest(Path(data['native_path'])):
        raise RuntimeError('validation build does not match current extension')
    if data['source_sha256'] != digest(ROOT/'src/lcbinint/magnification/adaptive_polar_impl.inc'):
        raise RuntimeError('validation source does not match current controller')
    updates = {(r['cohort'],str(r['id'])):r for r in json.loads((OUT/'reference-refinements.json').read_text())}
    refs = {(r['cohort'],str(r['id'])):updates.get((r['cohort'],str(r['id'])),r) for r in data['references']}
    rows = []
    for raw in data['rows']:
        r = dict(raw)
        ref = refs[r['cohort'],str(r['id'])]
        r['reference_valid'] = ref['valid']
        if ref['valid'] and 'result' in r:
            r['reference'] = ref['fine']
            r['relative_error'] = abs(r['result']['magnification']/ref['fine']-1)
            r['actual_to_indicator'] = abs(r['result']['magnification']-ref['fine'])/r['result']['error_indicator']
        rows.append(r)
    cells = []
    for cohort in ('development','fresh','new_holdout','confirmation_holdout'):
        for tol in (1e-3,1e-4,1e-5):
            selected = [r for r in rows if r['cohort']==cohort and r['target']==tol]
            valid = [r for r in selected if r['reference_valid'] and 'result' in r]
            cells.append(dict(cohort=cohort,target=tol,conditions=len(selected),
                accepted=sum(r.get('result',{}).get('estimated_target_met',False) for r in selected),
                validated=len(valid),false_accepts=sum(r['result']['estimated_target_met'] and r['relative_error']>tol for r in valid),
                maximum_target_fraction=max((r['relative_error']/tol for r in valid),default=None)))
    matched = []
    old = OUT.parent/'polar-local-adaptive-20261014'
    fixed_count = fixed_mismatch = 0
    for cohort,filename in [('development','paired-development.tsv'),('fresh','paired-fresh.tsv')]:
        baseline = {(r['sample_id'],r['method'],r['target']):r for r in csv.DictReader((old/filename).open(),delimiter='\t')}
        for raw in csv.DictReader((OUT/filename).open(),delimiter='\t'):
            r = dict(raw)
            if r['method'] in ('polar32','polar64'):
                fixed_count += 1
                fixed_mismatch += r['magnification'] != baseline[r['sample_id'],r['method'],r['target']]['magnification']
            r.update(cohort=cohort,target=float(r['target']),ms=float(r['ms']),magnification=float(r['magnification']),met=r['met']=='1')
            ref = refs[cohort,r['sample_id']]
            r['reference_valid'] = ref['valid']
            r['reference'] = ref.get('fine',ref['old']['fine'] if 'old' in ref else 0)
            r['accurate'] = ref['valid'] and math.isfinite(r['magnification']) and abs(r['magnification']/r['reference']-1)<=r['target']
            r['valid'] = r['accurate'] and (r['met'] or r['method'] in ('polar32','polar64'))
            matched.append(r)
    index = {(r['cohort'],r['sample_id'],r['target'],r['method']):r for r in matched}
    speed = []
    for group in ('high','development','fresh'):
        for tol in (1e-3,1e-4):
            selected = [r for r in matched if r['method']=='polar_adaptive' and r['target']==tol and
                (r['cohort']=='development' and r['reference']>=300 if group=='high' else r['cohort']==group)]
            comparison = dict(group=group,target=tol,conditions=len(selected),comparisons={})
            for method in ('cartesian8','cartesian16','polar64'):
                pairs = [(r,index[r['cohort'],r['sample_id'],tol,method]) for r in selected if r['valid'] and index[r['cohort'],r['sample_id'],tol,method]['valid']]
                comparison['comparisons'][method] = dict(pairs=len(pairs),ratio=geometric([b['ms']/a['ms'] for a,b in pairs]))
            speed.append(comparison)
    public = json.loads((OUT/'api-comparison.json').read_text())
    for r in public['rows']:
        ref = refs['development',r['sample_id']]
        r['accurate'] = ref['valid'] and abs(r['magnification']/ref['fine']-1)<=r['target']
    public_index = {(r['sample_id'],r['target'],r['method']):r for r in public['rows']}
    public_speed = []
    for tol in (1e-3,1e-4):
        selected = [r for r in public['rows'] if r['method']=='polar_adaptive' and r['target']==tol]
        item = dict(target=tol,median_polar_ms=statistics.median(r['ms'] for r in selected),comparisons={})
        for method in ('cartesian8','cartesian16','vbm'):
            pairs = [(r,public_index[r['sample_id'],tol,method]) for r in selected if r['met'] and r['accurate'] and public_index[r['sample_id'],tol,method]['accurate'] and public_index[r['sample_id'],tol,method]['met']!=False]
            item['comparisons'][method] = dict(pairs=len(pairs),ratio=geometric([b['ms']/a['ms'] for a,b in pairs]))
        public_speed.append(item)
    checks = json.loads((OUT/'api-check.json').read_text())
    validated = [r for r in rows if r['reference_valid'] and 'result' in r]
    summary = dict(conditions=len(rows),accepted=sum(r.get('result',{}).get('estimated_target_met',False) for r in rows),
        validated=len(validated),false_accepts=sum(r['result']['estimated_target_met'] and r['relative_error']>r['target'] for r in validated),
        uncertain_reference_conditions=[dict(id=r['id'],cohort=r['cohort'],target=r['target']) for r in rows if not r['reference_valid']],
        exceptions=[r for r in rows if 'exception' in r],contract_failures=sum(not r.get('contract',False) for r in rows),
        indicator_exceedances=sum(r['actual_to_indicator']>1 for r in validated),maximum_actual_to_indicator=max(r['actual_to_indicator'] for r in validated),
        cells=cells,native_speed=speed,public_speed=public_speed,checks=len(checks['checks']),check_failures=checks['failures'],
        fixed_polar_count=fixed_count,fixed_polar_mismatches=fixed_mismatch,certified=False,complete_error_model=False)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'annotated-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
    lines=['|cohort|relative target|accepted|validated references|false accepts|maximum actual error / target|',
           '|---|---:|---:|---:|---:|---:|']
    for c in cells:
        lines.append(f"|{c['cohort']}|{c['target']}|{c['accepted']}/{c['conditions']}|{c['validated']}|{c['false_accepts']}|{c['maximum_target_fraction']:.4f}|")
    speed_lines=['|cohort|target|Cartesian8 / polar|pairs|Cartesian16 / polar|pairs|fixed polar64 / polar|pairs|',
                 '|---|---:|---:|---:|---:|---:|---:|---:|']
    for item in speed:
        fields=[item['group'],str(item['target'])]
        for method in ('cartesian8','cartesian16','polar64'):
            c=item['comparisons'][method];fields += [f"{c['ratio']:.2f}",str(c['pairs'])]
        speed_lines.append('|'+ '|'.join(fields)+'|')
    api_lines=['|target|polar median ms|Cartesian8 / polar|pairs|VBM / polar|pairs|','|---|---:|---:|---:|---:|---:|']
    for item in public_speed:
        c,v=item['comparisons']['cartesian8'],item['comparisons']['vbm']
        api_lines.append(f"|{item['target']}|{item['median_polar_ms']:.3f}|{c['ratio']:.2f}|{c['pairs']}|{v['ratio']:.2f}|{v['pairs']}|")
    report=f'''# Polar algorithm maturity — 2026-10-14

最終ビルドで{len(rows)}条件を受理。収束を確認した独立参照を持つ{len(validated)}条件では誤受理{summary['false_accepts']}件、例外{len(summary['exceptions'])}件、誤差・受理のAPI契約違反{summary['contract_failures']}件。Uniform/linear LDの実用候補。誤差指標は経験的であり、`certified=false`, `complete_error_model=false`。

## Changed mechanism

- 相対誤差の許容値を最終fluxに追従させ、粗い初期fluxが過大でも受理判定を緩くしない。正の relative tolerance は absolute tolerance に優先する。
- 角度深さ上限に達した区間の誤差を集計し、これだけで予算を超えると resolution limit で停止する。縮められない誤差を残したまま他の区間を大量分割しない。最大角度深さは16。境界の分岐では区間のflux変動幅×角度幅を使い、重なる別像の一定fluxを境界誤差に含めない。これは証明済み上界ではない。
- 初期の全Simpson節点が細い像を外しても、種点の正のfluxと角度幅の指標から局所分割を続ける。均等な角度区間で円周を閉じ、最後だけ短い区間になる反射非対称を解消した。
- 未解決のcomponent supportに限り、既存の4方向probeをより近いoffsetまで延長する。画像数3/5を実際に観測してstraddleを確認する。必要時だけcaustic polylineも再構成する。無効な画像数は証拠に使わず、解けなければ未受理。元ID3616は近いprobeで解決した。
- 明示adaptive polarが点光源の早期終了で迂回されないようにし、tangent supportの保守的な誤差floorもAPIの受理状態へ反映する。範囲未解決時の誤差は無限大。
- 半径4ビンから開始し、各角度の実limb根とUniformの正確なr dr積分、linear LDの変数変換後の半径適応を保持。角度・半径の結果を再利用する。既定routingと固定polarには適応APIを適用していない。

## Accuracy evidence

元106 profile-specific入力、新規stress配置48×2 profiles、実装を固定した後の別seedの確認配置32×2 profiles。各入力をrelative1e-3/1e-4/1e-5で検証。新規のs=.6..2.5、q=1e-4..1、rho=1e-3..10^-0.5を乱数で選び、中心付近・planetary候補付近・一般配置を含めた。c=0/.25/.75/1を含む。sourceのtime軸に対するVBM座標は(-time,y)。seedは{SEED}と{SEED+1}。

{chr(10).join(lines)}

全{summary['conditions']}条件の受理はアルゴリズムの自己判定。独立参照が未収束のID1868 linear LDの3条件は精度成功数から除外した。VBM DarkのRelTol1e-7/1e-9が十分一致しない4入力のうち3入力は、VBM Uniform面積を別途source-radius方向に積分するlayer-cake法で確認した。残り1入力は30秒の参照予算に達した。`reference-refinements.json`に残す。参照値も数学的区間ではない。

当初の指標超過候補ID1141/1143も独立なLD積分で再検証した。VBM Darkは設定間で安定していたが、Uniform面積のlayer-cake積分とは約7.6e-6相対的に異なった。今回のpolarはlayer-cake参照と相対数e-9で一致した。設定間の安定性だけでは参照値の正確さを保証できない。layer-cake identityはF_LD=(1-c)F_uniform(rho)+c*integral_0^1 F_uniform(rho*sqrt(1-t^2))dt。これを使った全5入力の元参照と更新参照を保存する。再現時は`polar_reference_refinement.py --ids 1141 1143`も実行する。

指標値そのものを実誤差が超えた条件は{summary['indicator_exceedances']}件、最大 actual/indicator={summary['maximum_actual_to_indicator']:.3g}。要求toleranceの誤受理数と指標の上界性を分けて扱う。

API/physics検査{summary['checks']}件、失敗{summary['check_failures']}件。単一lens source-plane quadrature、角度wrapの反射、引数/LD lawの拒否、map budget後のcontext回復、半径/角度上限、絶対・相対誤差契約、初期積分点間の細い像を含む。native runnerはFiniteSourceResultとcontrollerの誤差・受理・深さの一致も確認した。

## Speed after the fixes

CPU0、OMP/BLAS各1 thread、warmup除外、method順序を交替、3回の中央値。nativeはsource-centre images/caustic準備を除外し、support、全積分、誤差、分割を含む。対応する両手法が参照精度を満たし、adaptiveが受理する組だけで幾何平均を計算。ID1868の未収束参照を速度成功対応からも除外。

{chr(10).join(speed_lines)}

公開Python APIはfresh LensModel/source-image/support準備を含む。VBMはfinite-source呼び出しでobject生成を除外。高A12入力、計96結果行。

{chr(10).join(api_lines)}

比<1は比較手法の方が速い。新規低・中Aを含む条件ではCartesianの方が速い層が残り、VBMも依然速い。今回の修正は精度判定と停止効率の改善であり、全域で最速という結果ではない。

固定polar32/64の{fixed_count}保存値との比較は不一致{fixed_mismatch}件。旧結果はpolar-local-adaptive-20261014に保持し、各実装試行もvalidation-*.jsonとbaseline.incに保持した。

## Reproduce and limits

`cmake --build build-adaptive-production -j2`、比較runnerをprovenance記載commandでbuild。`polar_maturity_validation.py`、`polar_local_adaptive_check.py`、`polar_reference_refinement.py`、native paired runner、公開API比較、最後に`polar_maturity_report.py`。診断出力先を変える際は`POLAR_CHECK_OUTPUT_DIR=tests/diagnostics/results/recal2026/polar-maturity-20261014`を指定。全入力/参照/不成功試行/生結果/sourceとbuild hashを保存。validationは入力とbuildが一致する場合だけnative結果をresumeし、build変更時は旧結果を保持してnativeを再計算する。

全物理parameterでの保証、接触極限の完全な誤差証明、非常に厳しいtolerance、triple lens、非linear LDは今回の達成範囲外。次の広いbenchmarkでは高Aと低Aを分け、精度成功と速度を同時に測る。既定への昇格には追加のcoverage検証が必要。変更はfeature/boundary-error-and-discriminant-support上の未コミット状態、master未マージ。
'''
    (OUT/'REPORT.md').write_text(report)
    source_files=['src/lcbinint/magnification/adaptive_polar_impl.inc','src/lcbinint/magnification/finite_source_magnifier.cpp','src/lcbinint/magnification/probe_diagnostics.hpp','src/lcbinint/magnification/probe_diagnostics.cpp','python/bind_lc.cpp']
    source_files += ['tests/diagnostics/recal2026/'+p for p in ('polar_maturity_validation.py','polar_maturity_report.py','polar_reference_refinement.py','polar_local_adaptive_check.py','polar_adaptive_comparison_runner.cpp','polar_adaptive_api_comparison.py')]
    provenance=dict(timestamp=datetime.now(timezone.utc).isoformat(),host=platform.node(),
        branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_hashes={f:digest(ROOT/f) for f in source_files},
        artifact_hashes={p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name not in ('provenance.json',)},
        native_sha256=digest(Path(data['native_path'])),seed=[SEED,SEED+1],cpu_affinity=[0],threads=1,
        build_command='cmake --build build-adaptive-production -j2',
        compiler_command='c++ -O3 -DNDEBUG -std=gnu++17 -fopenmp -Iinclude -Isrc tests/diagnostics/recal2026/polar_adaptive_comparison_runner.cpp -o '+str(OUT/'paired-runner')+' -Wl,--start-group build-adaptive-production/liblcbinint_lightcurve.a build-adaptive-production/liblcbinint_magnification.a -Wl,--end-group -Wl,-rpath,/home/nunota/.miniconda3/envs/myenv/lib /home/nunota/.miniconda3/envs/myenv/lib/libgsl.so /home/nunota/.miniconda3/envs/myenv/lib/libgslcblas.so -lm',
        python='/home/nunota/.miniconda3/envs/myenv/bin/python',native_timing='warmup excluded; rotated order; median of three; integration/support included; preplanned centre seeds/caustic excluded',
        public_timing=public['timing'],certified=False,complete_error_model=False)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('conditions','accepted','validated','false_accepts','contract_failures','indicator_exceedances','fixed_polar_mismatches','check_failures')}))

if __name__ == '__main__':
    main()
