"""Outer support reused across source radii, failures retained."""
import os,json,math,time,hashlib
from pathlib import Path
import VBMicrolensing
from .probe_build import activate

def main():
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
 n=activate()._lcbinint;base=Path('tests/diagnostics/results/recal2026');src=json.loads((base/'adaptive-image-area-v6/summary.json').read_text());inputs=[src['rows'][i]['input'] for i in (0,2,4,6,8)];vbm=VBMicrolensing.VBMicrolensing();vbm.a1=0;rows=[]
 for r in inputs:
  t0=time.perf_counter();t=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=16)
  state=n._nested_disk_area_from_trace(r['x'],r['y'],r['s'],1/r['q'],r['rho'],t['boundary_diagnostics'],t['centre_image_seeds']);setup=time.perf_counter()-t0
  for fraction in (1.,.8,.3,.03):
   radius=r['rho']*fraction;budget=math.pi*r['rho']**2*1e-7;t0=time.perf_counter();v=state.area(radius,budget);elapsed=time.perf_counter()-t0;refs=[]
   for tol in (1e-10,1e-11):vbm.Tol=tol;vbm.RelTol=tol;refs.append(float(vbm.BinaryMagDark(r['s'],r['q'],-r['x'],r['y'],radius,tol)))
   err=abs(v['area']-math.pi*radius**2*refs[-1]);again=state.area(radius,budget)
   assert again['area']==v['area'] or not v['target_met']
   assert again['lattice_map_evaluations']==v['lattice_map_evaluations'] and again['crossing_map_evaluations']==v['crossing_map_evaluations'] and again['boundary_map_evaluations']==v['boundary_map_evaluations']
   rows.append(dict(input=r,fraction=fraction,radius=radius,area_budget=budget,error=err,actual_within_budget=err<=budget,reference_magnifications=refs,setup_seconds=setup,refine_seconds=elapsed,**v));print(r['s'],fraction,'met',v['target_met'],'error/budget',err/budget,flush=True)
 out=base/'nested-disk-area-v7';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,cases=len(rows),accepted=sum(v['target_met'] for v in rows),accurate=sum(v['actual_within_budget'] for v in rows),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='One outer trace per geometry; represented lattice cached once; no repeated point-image solves; no support completeness certificate'),indent=2)+'\n')
if __name__=='__main__':main()
