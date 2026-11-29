"""Unmodified master LD route with ordinary component refinement enabled."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
 for key in list(os.environ):
  if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
 lc=activate();n=lc._lcbinint;assert not hasattr(n,'binary_adaptive_area')
 base=Path('tests/diagnostics/results/recal2026');src=json.loads((base/'nested-ld-v5/summary.json').read_text());inputs=[v['input'] for v in src['rows']];opts={k:lc.Options(source_bins=k,mode=1,max_source_bins=k,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.) for k in (64,128,256,512)};ld=n.LimbDarkening(.5,0)
 def calculate(r,k):return float(n.binary_ray_shooting(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=ld,options=opts[k]))
 rows=[]
 for r,saved in zip(inputs,src['rows']):
  values={str(k):calculate(r,k) for k in opts};rows.append(dict(input=r,reference=saved['references'][-1],values=values,errors={k:abs(v-saved['references'][-1]) for k,v in values.items()}))
 times=[]
 for repeat in range(3):
  sample={}
  for k in (list(opts) if repeat%2==0 else list(reversed(opts))):
   t=time.perf_counter()
   for r in inputs:calculate(r,k)
   sample[str(k)]=time.perf_counter()-t
  times.append(sample)
 out=base/'master-ld-cost-v1';out.mkdir(exist_ok=False);result=dict(rows=rows,batch_median_seconds={str(k):float(np.median([v[str(k)] for v in times])) for k in opts},counts={str(tol):{str(k):sum(v['errors'][str(k)]<=tol for v in rows) for k in opts} for tol in (1e-5,1e-7)},raw_timings=times,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),native_path=n.__file__,scope='Actual master build, experimental overlay OFF, no diagnostic flags, normal component refinement enabled; fixed grids are not guaranteed to meet requested precision; 3 scalar batch timings changing geometry');(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(result['counts'],result['batch_median_seconds'])
if __name__=='__main__':main()
