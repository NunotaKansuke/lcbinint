"""Single-grid boundary indicators versus independent VBM; no Richardson gate."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--worker',choices=['baseline','diagnostic']);args=parser.parse_args()
 if not args.worker:
  args.output.mkdir(parents=True,exist_ok=False)
  for mode in ('baseline','diagnostic'):
   with (args.output/(mode+'.log')).open('w') as log:
    subprocess.run([sys.executable,'-m','tests.diagnostics.recal2026.boundary_indicator_audit','--output',str(args.output),'--worker',mode],check=True,stdout=log,stderr=subprocess.STDOUT)
  b=json.loads((args.output/'baseline.json').read_text());d=json.loads((args.output/'diagnostic.json').read_text())
  if b['inputs']!=d['inputs']:raise RuntimeError('paired input mismatch')
  max_difference=max(abs(x['magnification']-y['magnification']) for x,y in zip(b['rows'],d['rows'],strict=True))
  result=dict(maximum_value_difference=max_difference,baseline_seconds=sum(r['seconds'] for r in b['rows']),diagnostic_seconds=sum(r['seconds'] for r in d['rows']),additional_map_evaluations=sum(r['counters']['boundary_model_extra_evaluations'] for r in d['rows']),reused_map_evaluations=sum(r['counters']['boundary_model_reused_evaluations'] for r in d['rows']),rows=d['rows'],status='UNCALIBRATED: model/curvature indicators do not bound total error')
  (args.output/'summary.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'},flush=True)
  for name in ('src/lcbinint/magnification/cartesian_run_fill.hpp','src/lcbinint/magnification/bennett_integration.hpp','src/lcbinint/magnification/finite_source_magnifier.cpp','tests/diagnostics/recal2026/boundary_indicator_audit.py'):
   source=Path(name);target=args.output/'source-snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
  return
 os.environ.update(LCBININT_PROBE_STATS='1',LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_CAUSTIC_FACTOR='1',LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD='1',LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT='1')
 if args.worker=='diagnostic':os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1'
 else:os.environ.pop('LCBININT_BOUNDARY_DIAGNOSTICS',None)
 from .probe_build import activate
 lc=activate();native=lc._lcbinint
 import numpy as np
 import VBMicrolensing
 from .geometry import caustic_branches
 from .probe_corpus import _branch_extent
 vbm=VBMicrolensing.VBMicrolensing();vbm.SetLDprofile(vbm.LDlinear)
 rows=[];inputs=[];references={};frame_failures=[]
 for s,q,factor in [(1.3,1e-4,1.),(1.1,1e-5,.3),(.6,.3,.25),(1.,1.,.3),(2.,.1,.25)]:
  branch=max(caustic_branches(s,q),key=_branch_extent);extent=_branch_extent(branch);centre=branch.mean(axis=0);rho=extent*factor
  for position,offset in enumerate((-.65,-.15,.15,.65)):
   x=float(centre[0]+offset*extent);y=float(centre[1]+.19*rho)
   point=native._binary_safety_diagnostic(s,1/q,x,y).magnification;vp=vbm.BinaryMag0(s,q,-x,y)
   if abs(point-vp)/max(abs(point),abs(vp),1)>1e-8:frame_failures.append(dict(s=s,q=q,x=x,y=y))
   for c in (0.,.5):
    vbm.a1=c;refs=[]
    for tol in (1e-7,1e-8):
     vbm.Tol=tol;vbm.RelTol=tol;refs.append(float(vbm.BinaryMagDark(s,q,-x,y,rho,tol)))
    for nbin in (16,64):
     curve=lc.LightCurve(lens='binary',options=lc.Options(coordinates='vbm',nbin=nbin,max_source_bins=nbin,inverse_ray_grid='cartesian',caustic_bins=1400,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.))
     params=dict(t0=0.,tE=1.,u0=y,alpha=0.,s=s,q=q,rho=rho,limb_darkening_c=c)
     inputs.append(dict(x=x,nbin=nbin,params=params))
     curve.info(np.array([x]),**dict(params,u0=y+.17*rho))
     native.reset_probe_counters();start=time.perf_counter();info=curve.info(np.array([x]),**params);elapsed=time.perf_counter()-start
     value=float(info.finite_source_magnifications[0]);counter=native.probe_counters();flux=np.pi*rho*rho*(1-c/3)
     model=counter['boundary_model_absolute_flux_residual']/flux;outer=counter['boundary_outer_curvature_flux_indicator']/flux
     row=dict(s=s,q=q,x=x,y=y,rho=rho,c=c,nbin=nbin,position=position,magnification=value,reference=refs[-1],references=refs,reference_stability=abs(refs[0]-refs[1]),absolute_error=abs(value-refs[-1]),model_indicator=model,outer_indicator=outer,combined_indicator=model+outer,seconds=elapsed,counters=counter)
     rows.append(row)
  print(s,q,'completed',len(rows),flush=True)
 extension=Path(native.__file__)
 (args.output/(args.worker+'.json')).write_text(json.dumps(dict(inputs=inputs,rows=rows,frame_failures=frame_failures,extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),vbm_module=VBMicrolensing.__file__,scope='Coarse Cartesian diagnostic with existing component refinement disabled on both sides; not production accuracy.'),indent=2))
 if frame_failures:raise RuntimeError('reference frame mismatch')

if __name__=='__main__':main()
