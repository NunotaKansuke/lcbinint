"""Bounded binary LD pilot with shared support versus independent disk calls."""
import os,json,math,time,hashlib
from pathlib import Path
import VBMicrolensing
from .probe_build import activate

def main():
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
 n=activate()._lcbinint;base=Path('tests/diagnostics/results/recal2026');src=json.loads((base/'adaptive-image-area-v6/summary.json').read_text());inputs=[src['rows'][i]['input'] for i in (0,2,4,6,8)];vbm=VBMicrolensing.VBMicrolensing();vbm.a1=.5;rows=[]
 for r in inputs:
  refs=[]
  for tol in (1e-9,1e-10):vbm.Tol=tol;vbm.RelTol=tol;refs.append(float(vbm.BinaryMagDark(r['s'],r['q'],-r['x'],r['y'],r['rho'],tol)))
  def run(shared):
   started=time.perf_counter();calls=[];failed=[];initial_trace_calls=0
   if shared:
    trace=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=16);initial_trace_calls=1
    disks=n._nested_disk_area_from_trace(r['x'],r['y'],r['s'],1/r['q'],r['rho'],trace['boundary_diagnostics'],trace['centre_image_seeds'])
    def provider(radius,budget):
     calls.append((radius,budget));v=disks.area(radius,budget)
     if not v['target_met']:failed.append(dict(radius=radius,budget=budget,diagnostic=v))
     return [v['area'],v['estimated_area_error']]
   else:
    def provider(radius,budget):
     calls.append((radius,budget));flux=math.pi*radius*radius
     v=n.binary_adaptive_area(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=radius,initial_bins=16,absolute_tolerance=budget/flux)
     if not v['estimated_target_met']:failed.append(dict(radius=radius,budget=budget,diagnostic=v));return [float('nan'),float('inf')]
     return [v['magnification']*flux,v['estimated_absolute_error']*flux]
   state=n.LimbLayerIntegralState(r['rho'],.5,0,provider);flux=math.pi*r['rho']**2*(1-.5/3)
   v=state.refine(flux*1e-5,256);elapsed=time.perf_counter()-started
   if shared:
    started_tight=time.perf_counter();tight=state.refine(flux*1e-7,512);tight.update(error=abs(tight['magnification']-refs[-1]),seconds=time.perf_counter()-started_tight);v['tight']=tight
    repeat=state.refine(flux*1e-7,512);v['tight_repeat_zero']=repeat['new_disk_calls']==0
   v.update(error=abs(v['magnification']-refs[-1]),total_seconds=elapsed,trace_calls=initial_trace_calls if shared else len(calls),provider_calls=len(calls),unique_radii=len(set(x[0] for x in calls)),failed_disks=failed)
   if shared:v['cache_snapshot']=disks.area(r['rho'],flux*1e-5/24)
   return v
  a=run(True);b=run(False);rows.append(dict(input=r,references=refs,shared=a,independent=b));print(r['s'],'shared',a['estimated_target_met'],a['error'],a['total_seconds'],'independent',b['estimated_target_met'],b['error'],b['total_seconds'],flush=True)
 out=base/'nested-ld-v5';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,cases=len(rows),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Linear LD c=.5, absolute magnification tolerance1e-5, scalar pilot timing includes trace/cache/support/adaptation; independent comparison is experiment disk kernel, not master; failures retained; single timing sample'),indent=2)+'\n')
if __name__=='__main__':main()
