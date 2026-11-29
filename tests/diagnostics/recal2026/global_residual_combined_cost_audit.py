"""Matched diagnostic on/off cost, including independent missed-image holdout."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
 for key in list(os.environ):
  if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1';n=activate()._lcbinint
 base=Path('tests/diagnostics/results/recal2026');a=json.loads((base/'native-global-residual-20261013-v4/summary.json').read_text());b=json.loads((base/'global-residual-fresh-holdout-20261013-v3/summary.json').read_text());rows=[v['input'] for v in a['rows']]+[dict(v,nbin=v['nbin']) for v in b['rows']]
 def run(r):return n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=r['nbin'])
 for r in rows:run(r)
 pairs=[]
 for repeat in range(9):
  pair={}
  for enabled in ((False,True) if repeat%2==0 else (True,False)):
   if enabled:os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1'
   else:os.environ.pop('LCBININT_ROW_RESIDUAL_DIAGNOSTICS',None)
   t=time.perf_counter()
   for r in rows:run(r)
   pair[str(enabled)]=time.perf_counter()-t
  pairs.append(pair)
 off=float(np.median([p['False'] for p in pairs]));on=float(np.median([p['True'] for p in pairs]));result=dict(cases=len(rows),repeats=9,baseline_seconds=off,with_candidate_seconds=on,relative_cost=on/off,median_paired_ratio=float(np.median([p['True']/p['False'] for p in pairs])),pairs=pairs,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Boundary recording and Python trace output included on both sides; geometries/source centres change; no default production or nbin-reduction claim')
 out=base/'global-residual-combined-cost-20261013-v1';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
