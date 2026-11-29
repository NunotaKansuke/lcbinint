"""Bounded scalar timing and error matrix: adaptive versus fixed grids."""
import os,json,time,math,hashlib,argparse
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--holdout');args=p.parse_args()
 for key in list(os.environ):
  if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
 lc=activate();n=lc._lcbinint;base=Path('tests/diagnostics/results/recal2026');source=json.loads((base/args.source/'summary.json').read_text());inputs=[r['input'] for r in source['rows']]
 if args.holdout:
  held=json.loads((base/args.holdout/'summary.json').read_text())
  inputs.extend(dict(r,reference=r['references'][-1]) for r in held['rows'])
 groups={}
 for r in inputs:groups.setdefault((r['s'],r['q']),[]).append(r)
 inputs=[group[i] for i in range(max(map(len,groups.values()))) for group in groups.values() if i<len(group)]
 assert all((a['s'],a['q'])!=(b['s'],b['q']) for a,b in zip(inputs,inputs[1:]))
 # Scalar calls include seed construction, coarse fill and adaptive work,
 # not export of full row traces. Changing geometry/centre in every batch.
 opts={k:lc.Options(source_bins=k,mode=1) for k in (64,128,256)}
 def fixed(r,k):return n.binary_ray_shooting(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],options=opts[k])
 def adaptive(r,tol):return n.binary_adaptive_area(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],initial_bins=16,absolute_tolerance=tol)
 rows=[]
 for r in inputs:
  vals={str(k):float(fixed(r,k)) for k in opts};adap={}
  for tol in (1e-5,1e-7):
   v=adaptive(r,tol);v['error']=abs(v['magnification']-r['reference']);adap[str(tol)]=v
  rows.append(dict(input=r,fixed_magnifications=vals,fixed_errors={k:abs(v-r['reference']) for k,v in vals.items()},adaptive=adap))
 pairs=[];names=['64','128','256','adaptive1e-05','adaptive1e-07']
 for repeat in range(7):
  sample={}
  for name in (names if repeat%2==0 else list(reversed(names))):
   t=time.perf_counter()
   for r in inputs:
    if name.startswith('adaptive'):adaptive(r,float(name[len('adaptive'):]))
    else:fixed(r,int(name))
   sample[name]=time.perf_counter()-t
  pairs.append(sample)
 times={name:float(np.median([p[name] for p in pairs])) for name in names}
 counts={}
 for tol in (1e-5,1e-7):
  counts[str(tol)]={k:sum(r['fixed_errors'][k]<=tol for r in rows) for k in ('64','128','256')}
  counts[str(tol)]['adaptive']=sum(r['adaptive'][str(tol)]['error']<=tol and r['adaptive'][str(tol)]['estimated_target_met'] for r in rows)
 out=base/args.output;out.mkdir(exist_ok=False);result=dict(rows=rows,counts=counts,batch_median_seconds=times,repeats=7,pairs=pairs,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Scalar calls per batch include all saved inputs, same experimental boundary kernel; fixed grids are comparison baselines, not a population nbin calibration or matched universal acceptance guarantee')
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print('counts',counts,'times',times)
if __name__=='__main__':main()
