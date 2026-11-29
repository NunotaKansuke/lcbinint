"""Same binary, interleaved local saddle on/off, matched references and costs."""
import json,os,time,hashlib
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
 lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');out=b/'shared-flux-saddle-paired-v1';out.mkdir(exist_ok=False)
 saved=[]
 for name in ['shared-flux-saddle-v1','shared-flux-saddle-resolution-v1','shared-flux-saddle-newgeometry-v1']:saved+=json.load(open(b/name/'summary.json'))['rows']
 opts={k:lc.Options(source_bins=k,mode=1,max_source_bins=k,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.) for k in [64,96,128,192,256,384,512]}
 def call(r,on):
  if on:os.environ.pop('LCBININT_DIAGNOSTIC_DISABLE_SADDLE',None)
  else:os.environ['LCBININT_DIAGNOSTIC_DISABLE_SADDLE']='1'
  i=r['input'];return n.binary_flux_estimate(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),options=opts[r['nbin']])
 rows=[]
 for r in saved:
  a=call(r,False);d=call(r,True);assert a['magnification']==d['magnification']==r['magnification'];assert d['error_indicator']==r['error_indicator'];assert d['extra_map_evaluations']==0
  rows.append(dict(input=r['input'],c=r['c'],nbin=r['nbin'],actual_error=r['actual_error'],before_ratio=a['error_indicator']/r['actual_error'],after_ratio=d['error_indicator']/r['actual_error'],introduced_underestimate=d['error_indicator']<.989*r['actual_error']<=a['error_indicator']))
 timing={}
 for c in [0.,.5,1.]:
  for bins in [128,512]:
   # Five changing pilot geometries, including cases with junctions.
   pilot=[dict(r,c=c,nbin=bins) for r in saved[:40] if r['c']==.5 and r['nbin']==128];raw=[]
   for on in [False,True]:
    for r in pilot:call(r,on)
   for repeat in range(9):
    sample={}
    for on in ([False,True] if repeat%2==0 else [True,False]):
     t=time.perf_counter()
     for r in pilot:call(r,on)
     sample['on' if on else 'off']=time.perf_counter()-t
    raw.append(sample)
   med={k:float(np.median([r[k] for r in raw])) for k in ['on','off']};med['ratio']=med['on']/med['off'];timing[f'{c}/{bins}']=dict(medians=med,raw=raw)
 os.environ.pop('LCBININT_DIAGNOSTIC_DISABLE_SADDLE',None)
 result=dict(rows=rows,timings=timing,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='139 matched conditions, same binary saddle on/off; 9 alternating paired timing batches, five changing geometries')
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 print('introduced bad',[(r['input']['s'],r['c'],r['nbin'],r['before_ratio'],r['after_ratio']) for r in rows if r['introduced_underestimate']]);print('existing bad',[(r['input']['s'],r['c'],r['nbin'],r['before_ratio'],r['after_ratio']) for r in rows if r['after_ratio']<.989]);print('timing',{k:v['medians'] for k,v in timing.items()})
if __name__=='__main__':main()
