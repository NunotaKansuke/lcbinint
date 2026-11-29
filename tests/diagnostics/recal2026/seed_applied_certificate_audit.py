"""Applied continuous seed witnesses plus incremental lattice certificates."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',choices=['critical','certified']);a=p.parse_args()
    if not a.worker:
        a.output.mkdir(parents=True,exist_ok=False)
        for mode in ('critical','certified'):
            with (a.output/(mode+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-m','tests.diagnostics.recal2026.seed_applied_certificate_audit','--output',str(a.output),'--worker',mode],stdout=log,stderr=subprocess.STDOUT,check=True)
            print(mode,'finished',flush=True)
        datasets=[json.loads((a.output/(m+'.json')).read_text()) for m in ('critical','certified')]
        if [r['input'] for r in datasets[0]['rows']]!=[r['input'] for r in datasets[1]['rows']]:raise RuntimeError('input mismatch')
        summary=dict(cases=len(datasets[0]['rows']),maximum_relative_difference=max(abs(b['magnification']-c['magnification'])/max(abs(b['magnification']),1) for b,c in zip(datasets[0]['rows'],datasets[1]['rows'])),native_sha256=datasets[1]['native_sha256'])
        for grid in ('cartesian','polar'):
            summary[grid]={}
            for mode,d in zip(('critical','certified'),datasets):
                rows=[r for r in d['rows'] if r['input']['grid']==grid];keys=['critical_support_calls','critical_support_proven','critical_support_unresolved','critical_support_seconds','critical_support_phase_queries','certified_solves',grid+'_coverage_calls',grid+'_coverage_certified',grid+'_coverage_unresolved',grid+'_coverage_repairs',grid+'_coverage_seconds']
                summary[grid][mode]=dict(seconds=sum(r['seconds'] for r in rows),counters={k:sum(r['counters'][k] for r in rows) for k in keys})
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True);return
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    os.environ.update(LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_PROBE_STATS='1',LCBININT_POLAR_GEOMETRY_GRID='1',LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT='1')
    if a.worker=='certified':os.environ.update(LCBININT_CRITICAL_SUPPORT_CERTIFICATE='1',LCBININT_SEED_LATTICE_CERTIFICATE='1')
    lc=activate();native=lc._lcbinint
    from .geometry import caustic_branches
    from .probe_corpus import _branch_extent
    rows=[]
    for s,q,factor in [(1.3,1e-4,1.),(1.1,1e-5,.3),(.6,.3,.25),(1.,1.,.3),(2.,.1,.25),(.7071067811865476,1.,.3),(2.,1.,.3)]:
        branch=max(caustic_branches(s,q),key=_branch_extent);extent=_branch_extent(branch);centre=branch.mean(axis=0);rho=extent*factor
        for grid in ('cartesian','polar'):
            for n in (16,64):
                curve=lc.LightCurve(lens='binary',options=lc.Options(coordinates='vbm',nbin=n,max_source_bins=n,inverse_ray_grid=grid,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.))
                for offset in (-.65,-.15,.15,.65):
                    x=float(centre[0]+offset*extent);y=float(centre[1]+.12*rho)
                    params=dict(t0=0.,tE=1.,u0=y,alpha=0.,s=s,q=q,rho=rho,limb_darkening_c=.5)
                    native.reset_probe_counters();start=time.perf_counter();info=curve.info(np.array([x]),**params);elapsed=time.perf_counter()-start
                    value=float(info.finite_source_magnifications[0])
                    if not np.isfinite(value):raise RuntimeError('nonfinite magnification')
                    rows.append(dict(input=dict(x=x,grid=grid,nbin=n,params=params),seconds=elapsed,magnification=value,converged=bool(info.finite_source_converged[0]),error_estimate=float(info.finite_source_error_estimates[0]),counters=dict(native.probe_counters())))
        print(s,q,'completed',len(rows),flush=True)
    (a.output/(a.worker+'.json')).write_text(json.dumps(dict(rows=rows,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()),indent=2))

if __name__=='__main__':main()
