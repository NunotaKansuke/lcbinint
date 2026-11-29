"""Check the entire bounded Cartesian lattice, reusing the actual run registry."""
import argparse,json,os,subprocess,sys,time,hashlib
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',choices=['critical','coverage']);a=p.parse_args()
    if not a.worker:
        a.output.mkdir(parents=True,exist_ok=False)
        for mode in ('critical','coverage'):
            with (a.output/(mode+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-m','tests.diagnostics.recal2026.seed_grid_coverage_audit','--output',str(a.output),'--worker',mode],stdout=log,stderr=subprocess.STDOUT,check=True)
        data=[json.loads((a.output/(m+'.json')).read_text()) for m in ('critical','coverage')]
        if [r['input'] for r in data[0]['rows']]!=[r['input'] for r in data[1]['rows']]:raise RuntimeError('input mismatch')
        result=dict(certified=sum(r['coverage_certified'] for r in data[1]['rows']),cases=len(data[1]['rows']),components_added=sum(r['coverage_components_added'] for r in data[1]['rows']),maximum_relative_difference=max(abs(b['magnification']-c['magnification'])/max(abs(b['magnification']),1) for b,c in zip(data[0]['rows'],data[1]['rows'])),critical_seconds=sum(r['seconds'] for r in data[0]['rows']),coverage_seconds=sum(r['seconds'] for r in data[1]['rows']),status='COARSE CARTESIAN LATTICE ONLY; no area or continuous-image acceptance')
        (a.output/'summary.json').write_text(json.dumps(result,indent=2));print(result,flush=True);return
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    os.environ.update(LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT='1')
    if a.worker=='coverage':os.environ['LCBININT_CARTESIAN_COVERAGE_CERTIFICATE']='1'
    native=activate()._lcbinint
    from .geometry import caustic_branches
    from .probe_corpus import _branch_extent
    rows=[]
    for s,q,factor in [(1.3,1e-4,1.),(1.1,1e-5,.3),(.6,.3,.25),(1.,1.,.3),(2.,.1,.25),(.7071067811865476,1.,.3),(2.,1.,.3)]:
        branch=max(caustic_branches(s,q),key=_branch_extent);extent=_branch_extent(branch);centre=branch.mean(axis=0);rho=extent*factor
        for n in (16,64):
            for repeat in range(2):
                for offset in (-.65,-.15,.15,.65):
                    x=float(centre[0]+offset*extent);y=float(centre[1]+.12*rho)
                    params=dict(s=s,q=1/q,rho=rho,source_bins=n)
                    start=time.perf_counter();trace=native.binary_cartesian_trace(x,y,**params);elapsed=time.perf_counter()-start
                    if not trace['complete']:raise RuntimeError('truncated fill trace')
                    rows.append(dict(repeat=repeat,input=dict(x=x,y=y,**params),seconds=elapsed,**{k:trace[k] for k in ['magnification','coverage_certified','coverage_boxes','coverage_unresolved','coverage_components_added']}))
        print(s,q,len(rows),'complete',flush=True)
    (a.output/(a.worker+'.json')).write_text(json.dumps(dict(rows=rows,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()),indent=2))

if __name__=='__main__':main()
