"""Unseen changing lens geometry; preserve every rejection and failed tolerance."""
import os,json,math,argparse,hashlib
from pathlib import Path
import numpy as np
import VBMicrolensing
from .probe_build import activate

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
 for key in list(os.environ):
  if key.startswith('LCBININT_') and key not in ('LCBININT_PROBE_BUILD','LCBININT_ADAPTIVE_LIGHT_INDICATOR'):os.environ.pop(key)
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
 n=activate()._lcbinint;vbm=VBMicrolensing.VBMicrolensing();vbm.a1=0;rng=np.random.default_rng(913571);base=Path('tests/diagnostics/results/recal2026');src=json.loads((base/'adaptive-image-area-v4/summary.json').read_text());inputs=[r['input'] for r in src['rows'] if r['input'].get('position')==0];rows=[]
 for r in inputs:
  for j in range(4):
   s=r['s']*(1+rng.uniform(-.05,.05));q=r['q']*math.exp(rng.uniform(-.2,.2));rho=r['rho']*math.exp(rng.uniform(-.2,.2));x=r['x']+r['rho']*rng.uniform(-.7,.7);y=r['y']+r['rho']*rng.uniform(-.5,.5);refs=[]
   for ref_tol in (1e-10,1e-11):
    vbm.Tol=ref_tol;vbm.RelTol=ref_tol;refs.append(float(vbm.BinaryMagDark(s,q,-x,y,rho,ref_tol)))
   point=n._binary_safety_diagnostic(s,1/q,x,y).magnification;assert abs(point-vbm.BinaryMag0(s,q,-x,y))<1e-8*max(1,point)
   values=[]
   for tol in (1e-5,1e-7):
    v=n.binary_adaptive_area(x,y,s=s,q=1/q,rho=rho,initial_bins=16,absolute_tolerance=tol);v['tolerance']=tol;v['error']=abs(v['magnification']-refs[-1]);values.append(v)
   row=dict(s=s,q=q,rho=rho,x=x,y=y,base_s=r['s'],index=j,references=refs,reference_stability=abs(refs[1]-refs[0]),outputs=values);rows.append(row)
   print(len(rows),s,q,'met',values[-1]['estimated_target_met'],'error',values[-1]['error'],flush=True)
 stats=[]
 for j,tol in enumerate((1e-5,1e-7)):
  vals=[r['outputs'][j] for r in rows];stats.append(dict(tolerance=tol,cases=len(vals),estimated_target_met=sum(v['estimated_target_met'] for v in vals),actual_within_tolerance=sum(v['error']<=tol for v in vals),false_accepts=sum(v['estimated_target_met'] and v['error']>tol for v in vals),rejected=sum(not v['estimated_target_met'] for v in vals),worst_error=max(v['error'] for v in vals)))
 out=base/args.output;out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,stats=stats,rng_seed=913571,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='20 unseen s/q/source/rho combinations; binary uniform-source prototype, error model not a guarantee'),indent=2)+'\n');print(stats)
if __name__=='__main__':main()
