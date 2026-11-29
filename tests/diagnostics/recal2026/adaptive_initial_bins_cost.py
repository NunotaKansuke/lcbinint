"""Matched starting-grid audit: directional adaptive 16/32/64 vs fixed oracle."""
import os, json, time, statistics, hashlib
from pathlib import Path
from .probe_build import activate

def main():
    root = Path('tests/diagnostics/results/recal2026')
    out = root / 'adaptive-initial-bins-v2'
    out.mkdir(exist_ok=False)
    for key in ['INTERIOR_BLOCKS', 'ADAPTIVE_COST_TRACE', 'ADAPTIVE_JUMP4',
                'ADAPTIVE_AXIS_RATIO', 'DISABLE_ROW_REUSE']:
        os.environ.pop('LCBININT_DIAGNOSTIC_' + key, None)
    os.environ['LCBININT_DIAGNOSTIC_DIRECTIONAL_ADAPTIVE'] = '1'
    lc = activate(); n = lc._lcbinint
    rows = json.loads((root/'directional-adaptive-audit-v4/summary.json').read_text())['rows']
    oracle = json.loads((root/'directional-adaptive-cost-v2/summary.json').read_text())['rows']
    def identity(r):
        return tuple(r['input'][k] for k in ['s','q','x','y','rho']) + (r['c'],r['tolerance'])
    bins = {identity(r):r['selected_bins'] for r in oracle}
    options = {k:lc.Options(source_bins=k,max_source_bins=k,mode=1,
        point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
        for k in [16,32,64,128,256,512]}
    def call(r, start):
        i=r['input']; kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],
                             limb_darkening=n.LimbDarkening(r['c'],0))
        if start == 'fixed':
            return n.binary_ray_shooting(i['x'],i['y'],**kw,options=options[bins[identity(r)]])
        return n.binary_adaptive_flux(i['x'],i['y'],**kw,initial_bins=start,
                    max_bins=512,absolute_tolerance=r['tolerance'],max_lattice_maps=1000000)
    checked=[]
    for tol in [1e-3,1e-4]:
        for c in [0,.5,1]:
            selected=[r for r in rows if r['c']==c and r['tolerance']==tol]
            for start in [16,32,64]:
                for r in selected:
                    g=call(r,start)
                    checked.append(dict(input=r['input'],c=c,tolerance=tol,
                        reference=r['reference'],
                        actual_error=abs(g['magnification']-r['reference']),**g))
    (out/'accuracy.json').write_text(json.dumps(checked,indent=2))
    groups=[]
    for tol in [1e-3,1e-4]:
        for c in [0,.5,1]:
            selected=[r for r in rows if r['c']==c and r['tolerance']==tol]
            modes=['fixed',16,32,64]; samples={str(m):[] for m in modes}
            for repeat in range(9):
                order=modes[repeat%4:]+modes[:repeat%4]
                if repeat%2: order=order[::-1]
                for start in order:
                    begin=time.perf_counter()
                    for r in selected: call(r,start)
                    samples[str(start)].append(time.perf_counter()-begin)
            med={k:statistics.median(v) for k,v in samples.items()}
            stats={}
            for start in [16,32,64]:
                rs=[r for r in checked if r['c']==c and r['tolerance']==tol and r['initial_bins']==start]
                stats[str(start)]=dict(actual_pass=sum(r['actual_error']<=tol for r in rs),
                    estimated_met=sum(r['estimated_target_met'] for r in rs),
                    false_accept=sum(r['estimated_target_met'] and r['actual_error']>tol for r in rs),
                    max_error=max(r['actual_error'] for r in rs),
                    maps=sum(r['new_lattice_maps'] for r in rs),
                    steps=sum(len(r['history']) for r in rs))
            g=dict(tolerance=tol,c=c,count=len(selected),samples=samples,medians=med,accuracy=stats)
            groups.append(g); print(json.dumps(g),flush=True)
    result=dict(groups=groups,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='One thread, nine rotated alternating batches; geometry changes between adjacent calls. Full scalar calls. Fixed oracle reference-selected bins, selection cost excluded. Same saved independent references, all failures retained. Directional axis ratio4, max512, map budget1e6.')
    (out/'summary.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__': main()
