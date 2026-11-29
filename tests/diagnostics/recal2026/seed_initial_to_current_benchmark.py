"""Direct initial-master versus current development route, saved identical inputs."""
import argparse,json,hashlib,os,subprocess,sys,time,statistics
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',choices=('initial','current'));p.add_argument('--current-build',default='build-boundary-support');p.add_argument('--stats',action='store_true');p.add_argument('--boundary',action='store_true');p.add_argument('--grid',choices=('cartesian','polar'));p.add_argument('--repeat',type=int,default=0);a=p.parse_args()
 if not a.worker:
  a.output.mkdir(parents=True,exist_ok=False)
  for mode in ('initial','current'):
   merged=[];native_sha=None
   for grid in ('cartesian','polar'):
    group=None
    for repeat in range(3):
     tag=f'{mode}-{grid}-r{repeat}'
     with (a.output/(tag+'.log')).open('w') as log:
      subprocess.run([sys.executable,'-m',__spec__.name,'--output',str(a.output),'--worker',mode,'--grid',grid,'--repeat',str(repeat),'--current-build',a.current_build]+(['--stats'] if a.stats else [])+(['--boundary'] if a.boundary else []),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
     data=json.loads((a.output/(tag+'.json')).read_text());native_sha=data['native_sha256']
     if group is None:group=data['rows']
     else:
      assert [v['input'] for v in group]==[v['input'] for v in data['rows']]
      for old,new in zip(group,data['rows']):
       for key in ('values','seconds','converged','counters'):old[key].extend(new[key])
    merged.extend(group)
   (a.output/(mode+'.json')).write_text(json.dumps(dict(native_sha256=native_sha,rows=merged),indent=2)+'\n')
  b,c=[json.loads((a.output/(m+'.json')).read_text()) for m in ('initial','current')];assert [x['input'] for x in b['rows']]==[x['input'] for x in c['rows']]
  result=dict(initial_sha=b['native_sha256'],current_sha=c['native_sha256'],grids={})
  for g in ('cartesian','polar'):
   br=[x for x in b['rows'] if x['input']['grid']==g];cr=[x for x in c['rows'] if x['input']['grid']==g]
   bt=statistics.median(sum(x['seconds'][j] for x in br) for j in range(3));ct=statistics.median(sum(x['seconds'][j] for x in cr) for j in range(3))
   result['grids'][g]=dict(cases=len(br),initial_seconds=bt,current_seconds=ct,time_reduction=1-ct/bt,speedup=bt/ct,maximum_relative_difference=max(abs(x-y)/max(abs(x),1) for v,w in zip(br,cr) for x,y in zip(v['values'],w['values'])),acceptance_mismatches=sum(v['converged']!=w['converged'] for v,w in zip(br,cr)))
  (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True);return
 for k in list(os.environ):
  if k.startswith('LCBININT_'):os.environ.pop(k)
 build=Path.cwd()/('build-seed-initial-comparison-20261012/native' if a.worker=='initial' else a.current_build);os.environ['LCBININT_PROBE_BUILD']=str(build)
 if a.worker=='current':os.environ.update(LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_CAUSTIC_FACTOR='1',LCBININT_POLAR_GEOMETRY_GRID='1',LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD='1',LCBININT_CRITICAL_CONTINUATION='1')
 if a.stats:os.environ['LCBININT_PROBE_STATS']='1'
 if a.boundary:os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1'
 from .probe_build import activate
 lc=activate();import numpy as np
 fixture=Path('tests/diagnostics/results/recal2026/seed-local-runtime-validation-high-20261012-v2/baseline.json')
 cases=[x['input'] for x in json.loads(fixture.read_text())['rows'] if x['input']['nbin']==256]
 # Reuse exact saved source/lens parameters, never regenerate from either build.
 rows=[]
 for g in ((a.grid,) if a.grid else ('cartesian','polar')):
  group=[x for x in cases if x['grid']==g]
  values=[[] for _ in group];seconds=[[] for _ in group];states=[[] for _ in group];counters=[[] for _ in group]
  for repeat in range(1):
   curve=lc.LightCurve(lens='binary',options=lc.Options(coordinates='vbm',nbin=256,max_source_bins=256,inverse_ray_grid=g,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.))
   for i,inp in enumerate(group):
    v=inp['case'];params=dict(t0=0.,tE=1.,u0=v['y'],alpha=0.,s=v['s'],q=v['q'],rho=v['rho'],limb_darkening_c=.5)
    if hasattr(lc._lcbinint,'reset_probe_counters'):lc._lcbinint.reset_probe_counters()
    t=time.perf_counter();info=curve.info(np.array([v['x']]),**params);seconds[i].append(time.perf_counter()-t);values[i].append(float(info.finite_source_magnifications[0]));states[i].append(bool(info.finite_source_converged[0]));counters[i].append(dict(lc._lcbinint.probe_counters()) if hasattr(lc._lcbinint,'probe_counters') else {})
   print(g,repeat,'finished',flush=True)
  rows.extend(dict(input=inp,values=v,seconds=t,converged=st,counters=co) for inp,v,t,st,co in zip(group,values,seconds,states,counters))
 (a.output/((f'{a.worker}-{a.grid}-r{a.repeat}' if a.grid else a.worker)+'.json')).write_text(json.dumps(dict(native_sha256=hashlib.sha256(Path(lc._lcbinint.__file__).read_bytes()).hexdigest(),rows=rows),indent=2)+'\n')

if __name__=='__main__':main()
