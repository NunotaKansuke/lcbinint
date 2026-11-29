"""Bounded paired first-geometry and changing-separation certificate cost."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',choices=('critical','certified'));a=p.parse_args()
    if not a.worker:
        a.output.mkdir(parents=True,exist_ok=False)
        for mode in ('critical','certified'):
            with (a.output/(mode+'.log')).open('w') as log:subprocess.run([sys.executable,'-m','tests.diagnostics.recal2026.seed_certificate_cost_audit','--output',str(a.output),'--worker',mode],stdout=log,stderr=subprocess.STDOUT,check=True)
        b,c=[json.loads((a.output/(m+'.json')).read_text()) for m in ('critical','certified')]
        if b['native_sha256']!=c['native_sha256']:raise RuntimeError('native changed')
        rows=[]
        for br,cr in zip(b['rows'],c['rows']):
            if br['inputs']!=cr['inputs']:raise RuntimeError('inputs changed')
            rows.append(dict(grid=br['grid'],workload=br['workload'],s=br['s'],critical_seconds=br['seconds'],certified_seconds=cr['seconds'],relative_difference=max(abs(x-y)/max(abs(x),1) for x,y in zip(br['values'],cr['values'])),calls=cr['counters']['critical_support_calls'],proven=cr['counters']['critical_support_proven'],unresolved=cr['counters']['critical_support_unresolved']))
        summary=dict(rows=rows,native_sha256=c['native_sha256'],scope='Two repeats; 4 epochs per call, three geometries, nbin16; not a full orbital-motion benchmark')
        for workload in ('cold','warm','changing'):
            selected=[r for r in rows if r['workload']==workload];summary[workload]=dict(ratio=sum(r['certified_seconds'] for r in selected)/sum(r['critical_seconds'] for r in selected),critical_seconds=sum(r['critical_seconds'] for r in selected),certified_seconds=sum(r['certified_seconds'] for r in selected),maximum_relative_difference=max(r['relative_difference'] for r in selected),proven=sum(r['proven'] for r in selected),calls=sum(r['calls'] for r in selected))
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print({w:summary[w] for w in ('cold','warm','changing')},flush=True);return
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    os.environ.update(LCBININT_PROBE_STATS='1',LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_CAUSTIC_FACTOR='1',LCBININT_POLAR_GEOMETRY_GRID='1',LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD='1')
    if a.worker=='certified':os.environ['LCBININT_CRITICAL_SUPPORT_CERTIFICATE']='1'
    from .probe_build import activate
    lc=activate();import numpy as np
    from .geometry import caustic_branches
    from .probe_corpus import _branch_extent
    rows=[]
    for s,q,factor in [(1.3,1e-4,1.),(.6,.3,.25),(1.,1.,.3)]:
        branch=max(caustic_branches(s,q),key=_branch_extent);extent=_branch_extent(branch);centre=branch.mean(axis=0);rho=factor*extent;times=np.linspace(centre[0]-.6*extent,centre[0]+.6*extent,4)
        for grid in ('cartesian','polar'):
            for workload in ('cold','warm','changing'):
                for repeat in range(2):
                    curve=lc.LightCurve(lens='binary',options=lc.Options(coordinates='vbm',nbin=16,max_source_bins=16,inverse_ray_grid=grid,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.))
                    offset={'cold':1,'warm':2,'changing':3}[workload]*1e-6+(repeat+1)*1e-7;base_s=s+offset
                    params=dict(t0=0.,tE=1.,u0=float(centre[1])+.12*rho,alpha=0.,s=base_s,q=q,rho=rho,limb_darkening_c=.5)
                    inputs=[dict(t=float(t),params=dict(params,s=base_s+j*1e-5 if workload=='changing' else base_s)) for j,t in enumerate(times)]
                    if workload=='warm':curve.info(times,**dict(params,u0=params['u0']+.17*rho))
                    lc._lcbinint.reset_probe_counters();started=time.perf_counter()
                    if workload=='changing':
                        info=[curve.info(np.array([r['t']]),**r['params']) for r in inputs];values=[float(i.finite_source_magnifications[0]) for i in info]
                    else:values=list(map(float,curve.info(times,**params).finite_source_magnifications))
                    rows.append(dict(grid=grid,workload=workload,s=s,inputs=inputs,values=values,seconds=time.perf_counter()-started,counters=dict(lc._lcbinint.probe_counters())))
        print(s,q,'finished',flush=True)
    (a.output/(a.worker+'.json')).write_text(json.dumps(dict(rows=rows,native_sha256=hashlib.sha256(Path(lc._lcbinint.__file__).read_bytes()).hexdigest()),indent=2))

if __name__=='__main__':main()
