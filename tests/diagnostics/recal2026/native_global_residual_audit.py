"""Parity and matched timing of global endpoint residual with short-turn repair."""
import os,json,math,time,hashlib
from pathlib import Path
import numpy as np
from .probe_build import activate
from .critical_height_residual_audit import estimate
from .rotated_boundary_patch_audit import select_patch,patch

def main():
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
    lc=activate();native=lc._lcbinint;base=Path('tests/diagnostics/results/recal2026');items=[]
    names=('cartesian-root-polish-20261013-v1','cartesian-root-polish-holdout-20261013-v1')
    for name in names:items.extend(t for t in json.loads((base/name/'traces.json').read_text()) if t['input']['c']==0)
    def run(item):
        r=item['input'];return native.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=r['nbin'])
    rows=[]
    for item in items:
        r=item['input'];flux=math.pi*r['rho']**2;os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1';out=run(item);candidate=out['row_residual_candidate']
        predicted,details=estimate(r,item['events'])
        selected=select_patch(item['events'])
        if selected is not None:
            _,i,j=selected;repair=patch(r,item['events'][i],item['events'][j],8);predicted+=repair['local_residual']+repair['tail']
        difference=abs(candidate['signed_area_residual']-predicted)/flux
        assert difference<1e-9,(r['key'],difference,candidate,details)
        assert candidate['unresolved_extrema']==0,(r['key'],candidate)
        os.environ.pop('LCBININT_ROW_RESIDUAL_DIAGNOSTICS');baseline=run(item);assert baseline['magnification']==out['magnification']
        value=out['magnification']+candidate['signed_area_residual']/flux
        rows.append(dict(input=r,baseline=baseline['magnification'],baseline_error=abs(baseline['magnification']-r['reference']),corrected_error=abs(value-r['reference']),candidate=candidate,python_difference=difference,on_off_exact=True))
    stats=[]
    for n in (16,64):
        group=[r for r in rows if r['input']['nbin']==n];ratios=[r['corrected_error']/r['baseline_error'] for r in group]
        stats.append(dict(nbin=n,cases=len(group),improved=sum(v<1 for v in ratios),median_error_ratio=float(np.median(ratios)),worst_error_ratio=max(ratios),local_turn_solves=sum(r['candidate']['local_turn_solves'] for r in group),extra_maps=sum(r['candidate']['extra_map_evaluations'] for r in group)))
    timings=[];order=sorted(items,key=lambda item:(item['input']['position'],item['input']['nbin'],item['input']['s']))
    for repeat in range(7):
        pair={}
        for enabled in ((False,True) if repeat%2==0 else (True,False)):
            if enabled:os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1'
            else:os.environ.pop('LCBININT_ROW_RESIDUAL_DIAGNOSTICS',None)
            start=time.perf_counter()
            for item in order:run(item)
            pair[str(enabled)]=time.perf_counter()-start
        timings.append(pair)
    old=float(np.median([p['False'] for p in timings]));new=float(np.median([p['True'] for p in timings]))
    out=base/'native-global-residual-20261013-v4';out.mkdir(exist_ok=False)
    summary=dict(rows=rows,stats=stats,parity_checks=len(rows),on_off_exact_checks=len(rows),baseline_seconds=old,with_candidate_seconds=new,relative_cost=new/old,timings=timings,timing_scope='Traced evaluations with changing geometries; both include boundary recording and Python output; no production speedup claim',native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),source_names=names,scope='Uniform-source single-level residual candidate, asymptotic not certified; historical failing inputs retained in regression set')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print({k:v for k,v in summary.items() if k not in ('rows','timings')})
if __name__=='__main__':main()
