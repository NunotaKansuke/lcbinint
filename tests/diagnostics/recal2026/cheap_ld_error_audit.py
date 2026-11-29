"""Paired same-kernel timing and independent LD accuracy; no new-radius solves."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
 for key in list(os.environ):
  if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
 lc=activate();n=lc._lcbinint;base=Path('tests/diagnostics/results/recal2026')
 inputs=json.loads((base/'nested-ld-v5/summary.json').read_text())['rows']
 refs={}
 for version in (1,2):
  for r in json.loads((base/f'ld-uniform-reference-split-v{version}/summary.json').read_text())['rows']:refs[(r['input']['s'],r['input']['q'])]=r['scipy_magnification']
 ld=n.LimbDarkening(.5,0);opts={k:lc.Options(source_bins=k,mode=1,max_source_bins=k,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.) for k in (64,128,256,512)}
 def call(r,k,cheap):
  f=n.binary_ld_flux_estimate if cheap else n.binary_ray_shooting
  return f(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=ld,options=opts[k])
 rows=[]
 for saved in inputs:
  r=saved['input'];ref=refs[(r['s'],r['q'])]
  for k in opts:
   plain=call(r,k,False);got=call(r,k,True)
   assert got['magnification']==plain,(r,k,plain,got)
   assert got['extra_map_evaluations']==0
   assert got['fill_calls']>0 and got['reused_edge_samples']>0
   assert not got['certified'] and not got['complete_error_model']
   # Scoped mode and counters must not contaminate the next ordinary call.
   assert call(r,k,False)==plain
   error=abs(plain-ref);rows.append(dict(s=r['s'],q=r['q'],nbin=k,reference=ref,actual_error=error,indicator_over_error=got['error_indicator']/error,**got))
 times=[]
 for repeat in range(7):
  sample={}
  for k in opts:
   sample[str(k)]={}
   for cheap in ([False,True] if repeat%2==0 else [True,False]):
    t=time.perf_counter()
    for saved in inputs:call(saved['input'],k,cheap)
    sample[str(k)]['cheap' if cheap else 'plain']=time.perf_counter()-t
  times.append(sample)
 medians={str(k):{name:float(np.median([v[str(k)][name] for v in times])) for name in ('plain','cheap')} for k in opts}
 for v in medians.values():v['ratio']=v['cheap']/v['plain']
 out=base/'cheap-ld-error-v3';out.mkdir(exist_ok=False)
 result=dict(rows=rows,timings=medians,raw_timings=times,native_path=n.__file__,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Five changing geometries, linear c=.5, actual master settings with normal component refinement, paired seven-batch medians; same fixed grid flux and cheap incomplete error indicator. No tolerance acceptance.')
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(medians,indent=2))
 print('indicator/error range',min(r['indicator_over_error'] for r in rows),max(r['indicator_over_error'] for r in rows))
 print('unresolved',sum(r['unresolved_edges'] for r in rows))
if __name__=='__main__':main()
