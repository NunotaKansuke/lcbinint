"""Matched cold/warm/changing-geometry timing with independent processes."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--worker',choices=['baseline','continuation']);args=parser.parse_args()
 if not args.worker:
  args.output.mkdir(parents=True,exist_ok=False)
  for mode in ('baseline','continuation'):
   with (args.output/(mode+'.log')).open('w') as log:
    subprocess.run([sys.executable,'-m','tests.diagnostics.recal2026.critical_continuation_lightcurve_audit','--output',str(args.output),'--worker',mode],check=True,stdout=log,stderr=subprocess.STDOUT)
  baseline=json.loads((args.output/'baseline.json').read_text());candidate=json.loads((args.output/'continuation.json').read_text());rows=[]
  for b,c in zip(baseline['rows'],candidate['rows'],strict=True):
   if b['input']!=c['input']:raise RuntimeError('paired numerical inputs differ')
   import numpy as np
   rows.append(dict(s=b['s'],q=b['q'],grid=b['grid'],nbin=b['nbin'],workload=b['workload'],baseline_seconds=float(np.median(b['seconds'])),candidate_seconds=float(np.median(c['seconds'])),maximum_relative_difference=max(abs(x-y)/max(abs(x),1.) for aa,bb in zip(b['values'],c['values']) for x,y in zip(aa,bb))))
  summary={}
  for workload in ('cold','warm','changing'):
   subset=[r for r in rows if r['workload']==workload]
   summary[workload]=dict(ratio=sum(r['candidate_seconds'] for r in subset)/sum(r['baseline_seconds'] for r in subset),maximum_relative_difference=max(r['maximum_relative_difference'] for r in subset))
  (args.output/'summary.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2));print(summary,flush=True)
  for name in ('src/lcbinint/magnification/finite_source_magnifier.cpp','src/lcbinint/magnification/critical_phase_enclosure.hpp','tests/diagnostics/recal2026/critical_continuation_lightcurve_audit.py'):
   source=Path(name);target=args.output/'source-snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
  return
 os.environ.update(LCBININT_PROBE_STATS='1',LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_CAUSTIC_FACTOR='1',LCBININT_POLAR_GEOMETRY_GRID='1',LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD='1')
 if args.worker=='continuation':os.environ['LCBININT_CRITICAL_CONTINUATION']='1'
 else:os.environ.pop('LCBININT_CRITICAL_CONTINUATION',None)
 from .probe_build import activate
 lc=activate();import numpy as np
 from .geometry import caustic_branches
 from .probe_corpus import _branch_extent
 rows=[]
 for s,q,factor in [(1.3,1e-4,1.),(1.1,1e-5,.3),(.6,.3,.25),(1.,1.,.3),(2.,.1,.25)]:
  # Generate identical source coordinates using the baseline geometry path.
  # Otherwise tiny changes in a symmetric branch mean alter u0 itself.
  os.environ.pop('LCBININT_CRITICAL_CONTINUATION',None)
  branch=max(caustic_branches(s,q),key=_branch_extent);extent=_branch_extent(branch);centre=branch.mean(axis=0);rho=extent*factor;times=np.linspace(centre[0]-.75*extent,centre[0]+.75*extent,16)
  if args.worker=='continuation':os.environ['LCBININT_CRITICAL_CONTINUATION']='1'
  for grid in ('cartesian','polar'):
   for nbin in (16,64):
    for workload in ('cold','warm','changing'):
     timings=[];values=[];counters=[]
     for repeat in range(3):
      curve=lc.LightCurve(lens='binary',options=lc.Options(coordinates='vbm',nbin=nbin,max_source_bins=nbin,inverse_ray_grid=grid,caustic_bins=1400,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.))
      # Geometry changes between repeats/workloads prevent process-level result reuse.
      base_s=s+(repeat+1)*1e-7+{'cold':1e-6,'warm':2e-6,'changing':3e-6}[workload]
      parameters=dict(t0=0.,tE=1.,u0=float(centre[1])+(repeat-1)*.12*rho,alpha=0.,s=base_s,q=q,rho=rho,limb_darkening_c=.5)
      if workload=='warm':curve.info(times,**dict(parameters,u0=parameters['u0']+.17*rho))
      lc._lcbinint.reset_probe_counters();start=time.perf_counter()
      if workload=='changing':
       mags=[]
       for j,t in enumerate(times):
        info=curve.info(np.array([t]),**dict(parameters,s=base_s+(j-7.5)*1e-5));mags.append(float(info.finite_source_magnifications[0]))
      else:mags=np.asarray(curve.info(times,**parameters).finite_source_magnifications).tolist()
      timings.append(time.perf_counter()-start);values.append(mags);counters.append(lc._lcbinint.probe_counters())
     rows.append(dict(s=s,q=q,grid=grid,nbin=nbin,workload=workload,input=dict(rho=rho,centre=centre.tolist(),times=times.tolist()),seconds=timings,values=values,counters=counters));print(s,q,grid,nbin,workload,timings,flush=True)
 extension=Path(lc._lcbinint.__file__)
 (args.output/(args.worker+'.json')).write_text(json.dumps(dict(rows=rows,extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),scope='16 epochs, static warm/cold plus separate calls with changing separation; not a full orbital-motion model benchmark.'),indent=2))

if __name__=='__main__':main()
