"""Whole represented image area with retained local adaptation, VBM references."""
import os,json,math,time,hashlib,argparse
from pathlib import Path
import VBMicrolensing
from .probe_build import activate

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
 for key in list(os.environ):
  if key.startswith('LCBININT_') and key not in ('LCBININT_PROBE_BUILD','LCBININT_ADAPTIVE_LIGHT_INDICATOR'):os.environ.pop(key)
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
 native=activate()._lcbinint;base=Path('tests/diagnostics/results/recal2026');inputs=[]
 old=json.loads((base/'native-global-residual-20261013-v4/summary.json').read_text())
 for r in old['rows']:
  if r['input']['nbin']==16:
   x=dict(r['input']);x['reference']=x['reference'];x['reference_stability']=x.get('reference_stability',x.get('reference_change',0));inputs.append(x)
 fresh=json.loads((base/'global-residual-fresh-holdout-20261013-v3/summary.json').read_text())
 for r in fresh['rows']:
  if r['nbin']==16:inputs.append(dict(r,reference=r['references'][-1]))
 vbm=VBMicrolensing.VBMicrolensing();vbm.a1=0;rows=[]
 for i,r in enumerate(inputs):
  r=dict(r);refs=[]
  for reference_tol in (1e-10,1e-11):
   vbm.Tol=reference_tol;vbm.RelTol=reference_tol;refs.append(float(vbm.BinaryMagDark(r['s'],r['q'],-r['x'],r['y'],r['rho'],reference_tol)))
  r['old_reference']=r['reference'];r['reference']=refs[-1];r['reference_stability']=abs(refs[1]-refs[0]);r['new_references']=refs
  t0=time.perf_counter();trace=native.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=16)
  state=native._adaptive_image_area_from_trace(r['x'],r['y'],r['s'],1/r['q'],r['rho'],trace['boundary_diagnostics'],trace['centre_image_seeds']);construction=time.perf_counter()-t0
  flux=math.pi*r['rho']**2;outputs=[]
  for tol in (1e-5,1e-7):
   t0=time.perf_counter();v=state.refine(flux*tol,40000);elapsed=time.perf_counter()-t0
   v.update(magnification=v['area']/flux,error=abs(v['area']/flux-r['reference']),tolerance=tol,refine_seconds=elapsed)
   outputs.append(v)
  last=outputs[-1];repeat=state.refine(flux*1e-7,40000)
  assert repeat['new_nodes']==0 and repeat['map_evaluations']==last['map_evaluations']
  record=dict(input=r,trace_complete=trace['complete'],construction_seconds=construction,outputs=outputs,repeat_exact=repeat['area']==last['area']);rows.append(record)
  print(i,r['s'],r['q'],'error',last['error'],'unresolved',last['unresolved_topology'],last['unresolved_panels'],'splits',last['splits'],flush=True)
 summary=[]
 for j,tol in enumerate((1e-5,1e-7)):
  group=[r['outputs'][j] for r in rows]
  summary.append(dict(tolerance=tol,cases=len(group),estimated_target_met=sum(v['estimated_target_met'] for v in group),actual_within_tolerance=sum(v['error']<=tol for v in group),worst_error=max(v['error'] for v in group),unresolved_topology=sum(v['unresolved_topology'] for v in group),unresolved_panels=sum(v['unresolved_panels'] for v in group)))
 out=base/args.output;out.mkdir(exist_ok=False);result=dict(rows=rows,summary=summary,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),scope='Uniform source, nbin16 coarse support, represented image area plus existing centre-seed small components; estimates not certified; includes failures')
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(summary)
if __name__=='__main__':main()
