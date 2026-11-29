"""Replay saved independent references; compare with last accepted estimator."""
import argparse,json,hashlib,time
from pathlib import Path
from .probe_build import activate

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--baseline',default='shared-flux-saddle-sensitivity-final-v1');p.add_argument('--low-offset',type=int,default=175);p.add_argument('--before-field',default='error_indicator');args=p.parse_args()
 lc=activate();n=lc._lcbinint;base=Path('tests/diagnostics/results/recal2026');out=base/args.output;out.mkdir(exist_ok=False)
 oldrows=json.loads((base/args.baseline/'summary.json').read_text())['rows'];rows=[]
 start=time.perf_counter()
 for old in oldrows:
  i=old['input'];k=old['nbin'];c=old['c'];o=lc.Options(source_bins=k,max_source_bins=k,mode=1,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
  kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(c,0),options=o)
  got=n.binary_flux_estimate(i['x'],i['y'],**kw)
  assert got['magnification']==old['magnification']==n.binary_ray_shooting(i['x'],i['y'],**kw)
  assert got['extra_map_evaluations']==0
  rows.append(dict(input=i,c=c,nbin=k,actual_error=old['actual_error'],reference=old['reference'],before_ratio=old[args.before_field]/old['actual_error'],indicator_over_error=got['error_indicator']/old['actual_error'],**got))
 def stats(rr,key):
  r=sorted(x[key] for x in rr);return dict(count=len(r),min=r[0],max=r[-1],median=r[len(r)//2],under90=sum(x<.9 for x in r),over2=sum(x>2 for x in r))
 summary={}
 for label,predicate in [('uniform',lambda r:r['c']==0),('LD',lambda r:r['c']>0)]:
  for band,lo,hi in [('all',0,float('inf')),('1e-4',3e-5,3e-4),('1e-3',3e-4,3e-3)]:
   rr=[r for r in rows if predicate(r) and lo<=r['actual_error']<hi];summary[label+'/'+band]={key:stats(rr,key) for key in ['before_ratio','indicator_over_error']}
 absolute_scale={}
 for label,predicate in [('uniform',lambda r:r['c']==0),('LD',lambda r:r['c']>0)]:
  absolute_scale[label]={}
  for band,lo,hi in [('1e-4',3e-5,3e-4),('1e-3',3e-4,3e-3)]:
   rr=[r for r in rows[args.low_offset:] if predicate(r) and lo<=r['actual_error']<hi];entry={'count':len(rr)}
   for label2,key in [('before','before_ratio'),('after','indicator_over_error')]:
    gaps=[(r[key]-1)*r['actual_error'] for r in rr]
    entry[label2]=dict(mean_abs_prediction_error=sum(map(abs,gaps))/len(gaps),max_underestimate=max([-g for g in gaps]+[0]),max_overestimate=max(gaps+[0]))
   absolute_scale[label][band]=entry
 result=dict(rows=rows,summary=summary,absolute_scale_low_resolution=absolute_scale,elapsed=time.perf_counter()-start,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest())
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2))
 print('new severe under',[(r['input']['s'],r['c'],r['nbin'],r['before_ratio'],r['indicator_over_error']) for r in rows if r['indicator_over_error']<.9<=r['before_ratio']])
if __name__=='__main__':main()
