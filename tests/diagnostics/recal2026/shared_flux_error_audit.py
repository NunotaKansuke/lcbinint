"""Shared uniform/LD same-grid model, paired cost and independent references."""
import os,json,time,hashlib,argparse
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--output",default="shared-flux-error-v14");args=parser.parse_args()
 for key in list(os.environ):
  if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
 lc=activate();n=lc._lcbinint;base=Path('tests/diagnostics/results/recal2026')
 inputs=[r['input'] for r in json.loads((base/'nested-ld-v5/summary.json').read_text())['rows']]
 old={(r['s'],r['q'],r['nbin']):r for r in json.loads((base/'cheap-ld-error-v3/summary.json').read_text())['rows']}
 refs={}
 for v in (1,2):
  for r in json.loads((base/f'ld-uniform-reference-split-v{v}/summary.json').read_text())['rows']:refs[(r['input']['s'],r['input']['q'])]=r['scipy_magnification']
 opts={k:lc.Options(source_bins=k,mode=1,max_source_bins=k,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.) for k in (64,128,256,512)}
 def call(r,k,c,cheap):
  f=n.binary_flux_estimate if cheap else n.binary_ray_shooting
  return f(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=n.LimbDarkening(c,0),options=opts[k])
 rows=[]
 for c in (0.,.5):
  for r in inputs:
   ref=r['reference'] if c==0 else refs[(r['s'],r['q'])]
   for k in opts:
    plain=call(r,k,c,False);got=call(r,k,c,True)
    assert plain==got['magnification'];assert got['extra_map_evaluations']==0
    assert got['fill_calls']>0 and (c==0 or got['reused_edge_samples']>0)
    assert call(r,k,c,False)==plain
    error=abs(plain-ref);row=dict(s=r['s'],q=r['q'],c=c,nbin=k,reference=ref,actual_error=error,indicator_over_error=got['error_indicator']/error,**got)
    if c:
     previous=old[(r['s'],r['q'],k)];row['previous_indicator']=previous['error_indicator'];row['boundary_reduction']=previous['boundary_indicator']/got['boundary_indicator'] if got['boundary_indicator'] else None
    rows.append(row)
 timings={}
 for c in (0.,.5):
  raw=[]
  for repeat in range(7):
   sample={}
   for k in opts:
    sample[str(k)]={}
    for cheap in ([False,True] if repeat%2==0 else [True,False]):
     t=time.perf_counter()
     for r in inputs:call(r,k,c,cheap)
     sample[str(k)]['cheap' if cheap else 'plain']=time.perf_counter()-t
   raw.append(sample)
  med={str(k):{name:float(np.median([v[str(k)][name] for v in raw])) for name in ('plain','cheap')} for k in opts}
  for v in med.values():v['ratio']=v['cheap']/v['plain']
  timings[str(c)]=dict(medians=med,raw=raw)
 out=base/args.output;out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,timings=timings,native_path=n.__file__,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Uniform and linear LD identical estimator and kernel; no global certification or tolerance acceptance; five changing geometries, paired seven-batch medians'),indent=2)+'\n')
 for c in (0.,.5):
  selected=[r for r in rows if r['c']==c];print('c',c,'indicator/error',min(r['indicator_over_error'] for r in selected),max(r['indicator_over_error'] for r in selected),'below',sum(r['indicator_over_error']<1 for r in selected),flush=True);print(timings[str(c)]['medians'],flush=True)
 print('boundary reductions',[r['boundary_reduction'] for r in rows if r['c'] and r['nbin']==512],flush=True)
if __name__=='__main__':main()
