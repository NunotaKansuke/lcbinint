"""Merge persisted shards without rerunning any solver."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import ast
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LIBRARIES=['vbm','microlux','microjax','autodiff_vbm','lcbinint']
source=json.loads((ROOT/'evidence/library_comparison_20261016/corrected_value_gradient_12cases/inputs.json').read_text())
PARAM_ORDER=['log_s','log_q','u0','alpha_rad','log_rho','log_tE','t0']
helper_names={'get_value_consensus','value_deviation','value_consistency','gradient_consensus','gradient_deviation','finite_number'}
nodes=[n for n in ast.parse((HERE/'benchmark.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name in helper_names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(HERE/'benchmark.py'),'exec'))
raw_dir=HERE/'merged_raw';raw_dir.mkdir(exist_ok=True)
report={'cases':{},'overall':{},'errors':[],'input_epoch_count':sum(len(c['times']) for c in source['cases']),
        'timing_scope':'cold process per case/library; first call separately; median of 3 synchronized steady calls; construction outside timer',
        'accuracy_scope':'cross-family consensus is descriptive, not an independent truth reference',
        'input_sha256':hashlib.sha256((ROOT/'evidence/library_comparison_20261016/corrected_value_gradient_12cases/inputs.json').read_bytes()).hexdigest()}
for c in source['cases']:
    case=c['id'];n=len(c['times']);merged={'times':np.asarray(c['times'])};timings={};statuses={};tasks={}
    for lib in LIBRARIES:
        shard=HERE/'shards'/case/lib
        if (shard/'task.json').exists():tasks[lib]=json.loads((shard/'task.json').read_text())
        if (shard/'summary.json').exists():
            entry=json.loads((shard/'summary.json').read_text()).get('cases',{}).get(case,{})
            timings.update(entry.get('timing',{}))
            statuses[lib]={k:v for k,v in entry.get('status',{}).items() if k.startswith(lib+'_')}
        p=shard/'raw'/f'{case}.npz'
        if p.exists():
            with np.load(p,allow_pickle=False) as a:
                for key in a.files:
                    if key=='times':np.testing.assert_array_equal(a[key],merged[key])
                    else:
                        if key in merged:raise RuntimeError(f'duplicate array {case}/{key}')
                        merged[key]=a[key]
        if tasks.get(lib,{}).get('status')=='failed':report['errors'].append(tasks[lib])
    np.savez_compressed(raw_dir/f'{case}.npz',**merged)
    vals={lib:merged['value__'+lib] for lib in LIBRARIES if 'value__'+lib in merged}
    grads={lib:merged['gradient__'+lib] for lib in LIBRARIES if 'gradient__'+lib in merged}
    if 'lcbinint' in grads and 'gradient_valid__lcbinint' in merged:
        grads['lcbinint']=np.where(merged['gradient_valid__lcbinint'],grads['lcbinint'],np.nan)
    vc,_=get_value_consensus(vals,n);gc,_=gradient_consensus(grads,n)
    info={'n_epochs':n,'timing':timings,'status':statuses,'tasks':tasks,
          'value_deviation_from_consensus':{lib:value_deviation(v,vc) for lib,v in vals.items()},
          'gradient_deviation_from_consensus':{lib:gradient_deviation(g,gc) for lib,g in grads.items()},
          'value_gradient_consistency':{lib:value_consistency(vals[lib],merged['value_plus_gradient__'+lib]) for lib in vals if 'value_plus_gradient__'+lib in merged}}
    report['cases'][case]=info
    for key,t in timings.items():
        o=report['overall'].setdefault(key,{'cases':0,'epochs':0,'sum_per_case_medians_ms':0.,'sum_first_calls_ms':0.})
        o['cases']+=1;o['epochs']+=n;o['sum_per_case_medians_ms']+=t['steady_median_ms'];o['sum_first_calls_ms']+=t['first_call_ms']
for o in report['overall'].values():
    o['epochs_per_second']=o['epochs']/(o['sum_per_case_medians_ms']/1000)
    o['complete_12_case_coverage']=o['cases']==len(source['cases'])
(HERE/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
lines=['# Five-library light-curve API rerun','',
'All measurements are newly executed. Historical arrays/timings are not reused. Inputs are the preserved 12 cases (3,317 epochs), including near_limb_contact_117.',
'', 'One CPU core, float64, common atol=rtol=1e-3 where exposed. MicroJAX CPU exposes fixed settings. Official VBM 5.6.1 is value-only; autodiff-vbm vendors VBM 5.5. Those implementations are related, not independent references.',
'', 'One fresh process per case/library. First-call compilation is separate from the median of three synchronized steady calls. The curve object is reused within a shard; target-geometry preparation is therefore excluded from steady calls when cached. The lcbinint public default is algebraic_boundary, using the explicit build-route-unified native binary and the cleaned Python source. JAX libraries use jacfwd(has_aux=True) for the full output-by-seven-parameter Jacobian. All derivatives are mapped to log_s, log_q, u0, alpha_rad, log_rho, log_tE, t0.',
'', '| Library / phase | Cases | Epochs | Sum of steady medians, ms | First-call sum, ms |', '|---|---:|---:|---:|---:|']
for lib in LIBRARIES:
    for phase in ['value','value_plus_gradient']:
        if lib=='vbm' and phase!='value':continue
        o=report['overall'].get(lib+'_'+phase)
        if o:lines.append(f"| {lib} / {phase} | {o['cases']}/12 | {o['epochs']} | {o['sum_per_case_medians_ms']:.3f} | {o['sum_first_calls_ms']:.3f} |")
        else:lines.append(f'| {lib} / {phase} | 0/12 | 0 | unavailable | unavailable |')
lines+=['','These are selected-case aggregate times, not a universal speed ranking. Compare only columns with identical complete coverage. Construction/import are outside timers. Unlike the historical shared-process benchmark, each case has its own cold JAX compilation.',
'', '## Per-case steady time (value / value+gradient, ms)', '', '| Case | N | VBM | MicroLUX | MicroJAX | autodiff-vbm | lcbinint |', '|---|---:|---:|---:|---:|---:|---:|']
for case,info in report['cases'].items():
    cells=[]
    for lib in LIBRARIES:
        t=info['timing'];v=t.get(lib+'_value',{}).get('steady_median_ms');g=t.get(lib+'_value_plus_gradient',{}).get('steady_median_ms')
        cells.append(('—' if v is None else f'{v:.3f}')+(' / '+('—' if g is None else f'{g:.3f}') if lib!='vbm' else ''))
    lines.append('| '+case+' | '+str(info['n_epochs'])+' | '+' | '.join(cells)+' |')
lines+=['','## Diagnostics and limits','',
'Finite outputs, numerical convergence, seed support and gradient-valid flags are distinct. Full status counts and value/gradient consistency are in summary.json; per-epoch arrays are in merged_raw/. Cross-library consensus deviations do not certify correctness. VBM and autodiff-vbm form one family in the value consensus.',
'',f"Failed or bounded tasks: {len(report['errors'])}. All tasks retain task.json, worker.log, metadata.json and raw arrays where available. Warnings (including MicroLUX capacity warnings) remain in worker.log. A missing phase is not silently excluded from an overall speed claim.",
'', 'The extra stratified_09 diagnostic is outside the original 12-case cohort and is not mixed into these totals. No solver tolerances, native implementations or external-library source files were changed by this measurement.',
'', 'Reproduce/resume: run coordinator.py in this directory with the existing myenv Python. It verifies input/runner/lcbinint hashes and skips persisted completed tasks. manifest.json records the one-worker, 900-second and monitored 8-GiB RSS limits. status.json records coordinator/worker PIDs and progress.']
(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'phase_coverage':{k:v['cases'] for k,v in report['overall'].items()},'failed_tasks':len(report['errors'])}))

import subprocess
import sys
subprocess.run([sys.executable,str(HERE/"validate.py")],check=True)
