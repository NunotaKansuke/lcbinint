"""Dense-probe reference versus reduced runtime on changing lens geometries.

Separate subprocesses, saved actual inputs, failure rows retained. Optional
coarse lattice audit is diagnostic only and never part of runtime timing.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--worker',choices=('baseline','runtime','lattice','dense-lattice'));ap.add_argument('--disable-outer',action='store_true');ap.add_argument('--all-coarse',action='store_true');ap.add_argument('--matched-frontier',action='store_true');ap.add_argument('--high-resolution',action='store_true');ap.add_argument('--bins',type=int,nargs='+')
    ap.add_argument("--interval-representatives",type=int)
    a=ap.parse_args()
    if not a.worker:
        a.output.mkdir(parents=True,exist_ok=False)
        for mode in ('baseline','runtime','lattice'):
            with (a.output/(mode+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-m',__spec__.name,'--output',str(a.output),'--worker',mode]+(['--interval-representatives',str(a.interval_representatives)] if a.interval_representatives is not None else [])+(['--disable-outer'] if a.disable_outer else [])+(['--all-coarse'] if a.all_coarse else [])+(['--matched-frontier'] if a.matched_frontier else [])+(['--high-resolution'] if a.high_resolution else [])+(['--bins']+list(map(str,a.bins)) if a.bins else []),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            print(mode,'completed',flush=True)
        d={m:json.loads((a.output/(m+'.json')).read_text()) for m in ('baseline','runtime','lattice')}
        assert len({v['native_sha256'] for v in d.values()})==1
        b,c=d['baseline']['rows'],d['runtime']['rows'];assert [x['input'] for x in b]==[x['input'] for x in c]
        failures=[]
        for x,y in zip(b,c):
            rel=abs(x['value']-y['value'])/max(abs(x['value']),1)
            if rel>1e-10 or x['converged']!=y['converged']:
                failures.append(dict(input=x['input'],relative_difference=rel,baseline=x['value'],runtime=y['value'],baseline_converged=x['converged'],runtime_converged=y['converged']))
        result=dict(cases=len(b),native_sha256=d['runtime']['native_sha256'],maximum_relative_difference=max(abs(x['value']-y['value'])/max(abs(x['value']),1) for x,y in zip(b,c)),failures=failures,grids={})
        for grid in ('cartesian','polar'):
            result['grids'][grid]={}
            for m in ('baseline','runtime'):
                rows=[x for x in d[m]['rows'] if x['input']['grid']==grid]
                result['grids'][grid][m]=dict(seconds=sum(x['seconds'] for x in rows),additional_root_requests=sum(x['counters']['certified_solves'] for x in rows),full_audit_calls=sum(x['counters']['critical_support_calls'] for x in rows),incremental_root_requests=sum(x['counters']['critical_incremental_solves'] for x in rows))
        coarse={(json.dumps(x['input'],sort_keys=True)):x for x in c if x['input']['coarse']}
        checks=[]
        for row in d['lattice']['rows']:
            ref=coarse[json.dumps(row['input'],sort_keys=True)];g=row['input']['grid'];counts=row['counters']
            checks.append(dict(input=row['input'],relative_difference=abs(ref['value']-row['value'])/max(abs(ref['value']),1),complete=counts[g+'_coverage_certified']>0 and counts[g+'_coverage_unresolved']==0,repairs=counts[g+'_coverage_repairs']))
        result['lattice_checks']=checks
        (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print({k:v for k,v in result.items() if k not in ('lattice_checks','failures')},'failure_count',len(failures),flush=True)
        if failures or any(x['relative_difference']>1e-10 or x['repairs'] for x in checks):raise RuntimeError('scientific comparison failed; saved all rows')
        return
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    os.environ.update(LCBININT_PROBE_STATS='1',LCBININT_POLAR_GEOMETRY_GRID='1',LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD='1')
    if a.matched_frontier:os.environ['LCBININT_POLAR_DIAGONAL_FRONTIER']='1'
    if a.disable_outer:os.environ['LCBININT_DISABLE_BENNETT_OUTER']='1'
    if a.worker not in ('baseline','dense-lattice'):os.environ.update(LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_CAUSTIC_FACTOR='1')
    if a.interval_representatives is not None and a.worker not in ('baseline','dense-lattice'):
        os.environ['LCBININT_PROBE_INTERVAL_REPRESENTATIVES']=str(a.interval_representatives)
    if a.worker in ('lattice','dense-lattice'):os.environ['LCBININT_SEED_LATTICE_CERTIFICATE']='1'
    from .probe_build import activate
    lc=activate();import numpy as np
    from .geometry import caustic_branches
    from .probe_corpus import _branch_extent,_turning_angles,_cusp_indices,_tangency_positions
    inp=a.output/'inputs.json'
    if not inp.exists():
        cases=[]
        geometries=[(.6,.3),(.8,.01),(1.,.001),(1.05,.001),(1.3,.0001),(1.1,.00001),(2.,.1),(.7071067811865476,1.),(2.,1.)]
        for gi,(s,q) in enumerate(geometries):
            branches=caustic_branches(s,q)
            for kind,branch in [('large',max(branches,key=_branch_extent)),('small',min(branches,key=_branch_extent))]:
                extent=_branch_extent(branch);rho=.15*extent
                angles=_turning_angles(branch);smooth=int(np.argsort(angles)[len(angles)//2]);cusp=_cusp_indices(branch,1)[0]
                for family,index in [('fold',smooth),('cusp',cusp)]:
                    positions=_tangency_positions(branch,index,rho,family)
                    for pi in (0,3,6,len(positions)-1):
                        pos=positions[pi]
                        # Every target has fresh s and q; no unchanged geometry warmup.
                        eps=(len(cases)+1)*1e-7
                        cases.append(dict(family=family,branch=kind,x=pos['x'],y=pos['y'],s=s*(1+eps),q=q*(1+eps),rho=rho))
            centre=min(branches,key=_branch_extent).mean(axis=0);ext=_branch_extent(min(branches,key=_branch_extent))
            cases.append(dict(family='swallowed',branch='small',x=float(centre[0]),y=float(centre[1]),s=s*(1+1e-5),q=q,rho=2*ext))
        for sign in (1,-1):
            cases.append(dict(family='diagonal',branch='known',x=sign*.012725093072080695,y=.0044537825752281948,s=.6,q=.3,rho=.089075651504564007))
        inp.write_text(json.dumps(cases,indent=2)+'\n')
    cases=json.loads(inp.read_text());rows=[]
    if a.high_resolution:
        cases=[c for i,c in enumerate(cases) if c['family']=='diagonal'
               or (i%17 in (0,2,4,6) and c['branch']=='large')
               or (i%17 in (8,12) and c['q']>=.01)]
    for grid in ('cartesian','polar'):
        for n in (a.bins or ((128,256) if a.high_resolution else (8,16))):
            curve=lc.LightCurve(lens='binary',options=lc.Options(coordinates='vbm',nbin=n,max_source_bins=n,inverse_ray_grid=grid,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.))
            for i,case in enumerate(cases):
                # First case per geometry plus known omissions, coarse-only diagnostic.
                coarse=a.all_coarse or (n==8 and (i%17==0 or case['family']=='diagonal'))
                if a.worker in ('lattice','dense-lattice') and (not coarse or (not a.all_coarse and i%17!=0)):continue
                if coarse:os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
                else:os.environ.pop('LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT',None)
                params=dict(t0=0.,tE=1.,u0=case['y'],alpha=0.,s=case['s'],q=case['q'],rho=case['rho'],limb_darkening_c=.5)
                (a.output/(a.worker+'-active.json')).write_text(json.dumps(dict(grid=grid,nbin=n,index=i,case=case),indent=2))
                lc._lcbinint.reset_probe_counters();t=time.perf_counter();info=curve.info(np.array([case['x']]),**params);elapsed=time.perf_counter()-t
                value=float(info.finite_source_magnifications[0]);assert np.isfinite(value)
                rows.append(dict(input=dict(case=case,grid=grid,nbin=n,coarse=coarse),value=value,converged=bool(info.finite_source_converged[0]),seconds=elapsed,counters=dict(lc._lcbinint.probe_counters())))
                with (a.output/(a.worker+'-checkpoint.jsonl')).open('a') as checkpoint:checkpoint.write(json.dumps(rows[-1])+'\n')
                if i%20==0:print(grid,n,i,'progress',flush=True)
            print(grid,n,len(rows),'done',flush=True)
    data=dict(native_sha256=hashlib.sha256(Path(lc._lcbinint.__file__).read_bytes()).hexdigest(),rows=rows)
    (a.output/(a.worker+'.json')).write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':main()
