"""Local omitted-row scan candidate: independent errors and matched full calls."""
import os,json,time,statistics,hashlib,argparse
from pathlib import Path
from .probe_build import activate

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='native-local-vertical-v1');p.add_argument('--horizontal',action='store_true');p.add_argument('--horizontal-only',action='store_true');p.add_argument('--strips',action='store_true');args=p.parse_args()
    root=Path('tests/diagnostics/results/recal2026');out=root/args.output;out.mkdir(exist_ok=True)
    for key in ['CAP_CLIP_PAD','ROW_PANEL_TRACE','INTERIOR_BLOCKS','ADAPTIVE_COST_TRACE','ADAPTIVE_JUMP4','ADAPTIVE_AXIS_RATIO','DISABLE_ROW_REUSE','AUDIT_BOUNDARY_STRIPS','AUDIT_INTERPOLATED_ROWS','STRIP_SETUP_GATE']:
        os.environ.pop('LCBININT_DIAGNOSTIC_'+key,None)
    os.environ['LCBININT_DIAGNOSTIC_DIRECTIONAL_ADAPTIVE']='1'
    lc=activate();n=lc._lcbinint
    saved=json.loads((root/'local-row-interpolation-v10/accuracy.json').read_text())
    base=[r for r in saved if r['source']=='main'];fresh=[r for r in saved if r['source']=='fresh']
    oracle=json.loads((root/'directional-adaptive-cost-v2/summary.json').read_text())['rows']
    def identity(r):return tuple(r['input'][k] for k in ['s','q','x','y','rho'])+(r['c'],r['tolerance'])
    bins={identity(r):r['selected_bins'] for r in oracle}
    options={k:lc.Options(source_bins=k,max_source_bins=k,mode=1,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.) for k in [16,32,64,128,256,512]}
    def fixed(r):
        for key in ['LOCAL_ROW_INTERPOLATION','LOCAL_HORIZONTAL_ROWS','LOCAL_BOUNDARY_STRIPS','LOCAL_VERTICAL_CAPS']:
            os.environ.pop('LCBININT_DIAGNOSTIC_'+key,None)
        i=r['input'];return n.binary_ray_shooting(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),options=options[bins[identity(r)]])
    def call(r,local):
        os.environ['LCBININT_DIAGNOSTIC_LOCAL_ROW_INTERPOLATION']='1'
        os.environ['LCBININT_DIAGNOSTIC_LOCAL_BOUNDARY_STRIPS']='1'
        if local:os.environ['LCBININT_DIAGNOSTIC_LOCAL_VERTICAL_CAPS']='1'
        else:os.environ.pop('LCBININT_DIAGNOSTIC_LOCAL_VERTICAL_CAPS',None)
        i=r['input'];return n.binary_adaptive_flux(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],
            limb_darkening=n.LimbDarkening(r['c'],0),initial_bins=16,max_bins=512,
            absolute_tolerance=r['tolerance'],max_lattice_maps=1000000)
    checked=[]
    for source,rs in [('main',base),('fresh',fresh)]:
        for r in rs:
            baseline=call(r,False)
            for k in ['magnification','error_indicator','new_lattice_maps','history','components']:
                assert baseline[k]==r[k],(source,k,r['input'])
            g=call(r,True);checked.append(dict(source=source,input=r['input'],c=r['c'],
                tolerance=r['tolerance'],reference=r['reference'],actual_error=abs(g['magnification']-r['reference']),**g))
    (out/'accuracy.json').write_text(json.dumps(checked,indent=2))
    groups=[]
    for tol in [1e-3,1e-4]:
        for c in [0,.5,1]:
            selected=[r for r in base if r['c']==c and r['tolerance']==tol]
            modes=['fixed','baseline','local'];samples={m:[] for m in modes}
            for repeat in range(9):
                order=modes[repeat%3:]+modes[:repeat%3]
                if repeat%2:order=order[::-1]
                for mode in order:
                    begin=time.perf_counter()
                    for r in selected:
                        if mode=='fixed':fixed(r)
                        else:call(r,mode=='local')
                    samples[mode].append(time.perf_counter()-begin)
            med={k:statistics.median(v) for k,v in samples.items()}
            rs=[r for r in checked if r['source']=='main' and r['c']==c and r['tolerance']==tol]
            g=dict(tolerance=tol,c=c,count=len(rs),samples=samples,medians=med,
                local_over_baseline=med['local']/med['baseline'],actual_pass=sum(r['actual_error']<=tol for r in rs),
                local_over_fixed=med['local']/med['fixed'],
                estimated_met=sum(r['estimated_target_met'] for r in rs),
                false_accept=sum(r['estimated_target_met'] and r['actual_error']>tol for r in rs),
                maps=sum(r['new_lattice_maps'] for r in rs),baseline_maps=sum(r['new_lattice_maps'] for r in selected),
                interpolated_rows=sum(r['interpolated_rows'] for r in rs),attempts=sum(r['row_interpolation_attempts'] for r in rs),
                outcomes=[sum(r['row_interpolation_outcomes'][j] for r in rs) for j in range(7)],
                retained_horizontal_rows=sum(r['retained_horizontal_rows'] for r in rs),
                retained_boundary_strip_rows=sum(r['retained_boundary_strip_rows'] for r in rs),
                strip_support_checks=sum(r['strip_support_checks'] for r in rs),strip_support_rejects=sum(r['strip_support_rejects'] for r in rs),
                cap_extensions=sum(r['cap_extensions'] for r in rs),reused_cap_rows=sum(r['reused_cap_rows'] for r in rs),cap_trials=sum(r['cap_trials'] for r in rs),cap_adopted=sum(r['cap_adopted'] for r in rs),cap_rejected=sum(r['cap_rejected'] for r in rs),max_error=max(r['actual_error'] for r in rs));groups.append(g);print(json.dumps(g),flush=True)
    (out/'summary.json').write_text(json.dumps(dict(groups=groups,
        fresh_pass=sum(r['actual_error']<=r['tolerance'] for r in checked if r['source']=='fresh'),
        native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),
        scope='Saved independent references, all failures retained; baseline exact regression. One thread, nine alternating batches per profile, changing geometry between adjacent calls; full scalar timing, no builds.'),indent=2))

if __name__=='__main__':main()
