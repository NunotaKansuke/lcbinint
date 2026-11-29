"""Matched end-to-end accuracy and timing, with a reference-informed fixed oracle."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=0);args=p.parse_args();lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');rs=json.load(open(b/'adaptive-shared-flux-audit-v1/summary.json'))['rows'];rs=rs[:args.limit] if args.limit else rs;out=b/args.output;out.mkdir(exist_ok=False)
 options={k:lc.Options(source_bins=k,max_source_bins=k,mode=1,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.) for k in [16,32,64,128,256,512]}
 def fixed(r,k):
  i=r['input'];return n.binary_ray_shooting(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),options=options[k])
 auto_options={t:lc.Options(source_bins=None,max_source_bins=512,mode=1,finite_source_tol=t,finite_source_reltol=0.,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.) for t in [1e-3,1e-4]}
 def normal_auto(r):
  i=r['input']
  try:return n.binary_ray_shooting(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),options=auto_options[r['tolerance']])
  except RuntimeError:return None
 def adaptive(r):
  i=r['input'];return n.binary_adaptive_flux(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'])
 validated=[]
 for r in rs:
  checks=[];selected=None
  for k in options:
   value=fixed(r,k);error=abs(value-r['reference']);checks.append(dict(nbin=k,error=error))
   if error<=r['tolerance']:selected=k;break
  g=adaptive(r);auto_value=normal_auto(r);validated.append(dict(auto_magnification=auto_value,auto_error=(abs(auto_value-r['reference']) if auto_value is not None else None),input=r['input'],c=r['c'],tolerance=r['tolerance'],fixed_checks=checks,selected_bins=selected,adaptive=g,adaptive_error=abs(g['magnification']-r['reference'])))
 timings={}
 for tol in [1e-3,1e-4]:
  indices=[j for j,r in enumerate(rs) if r['tolerance']==tol and validated[j]['selected_bins'] is not None];raw=[]
  for repeat in range(7):
   v={}
   for mode in (['fixed','adaptive','auto'] if repeat%2==0 else ['auto','adaptive','fixed']):
    start=time.perf_counter()
    for j in indices:
     if mode=='fixed':fixed(rs[j],validated[j]['selected_bins'])
     elif mode=='auto':normal_auto(rs[j])
     else:adaptive(rs[j])
    v[mode]=time.perf_counter()-start
   raw.append(v)
  med={k:float(np.median([v[k] for v in raw])) for k in ['fixed','adaptive','auto']};med['ratio']=med['adaptive']/med['fixed'];med['adaptive_over_auto']=med['adaptive']/med['auto'];timings[str(tol)]=dict(count=len(indices),medians=med,raw=raw,auto_failures=sum(validated[j]['auto_magnification'] is None for j in indices),auto_actual_pass=sum(validated[j]['auto_error'] is not None and validated[j]['auto_error']<=tol for j in indices))
 (out/'summary.json').write_text(json.dumps(dict(rows=validated,timings=timings,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Ordinary fixed route with standard component refinement enabled. Reference-informed minimum passing fixed bins is an oracle comparator, not a production policy. Normal automatic empirical selector with absolute-only tolerance and cap512 also measured; its actual errors retained. Adaptive failures retained. One thread,7 alternating batches, no compilation during timing.'),indent=2)+'\n');print(timings)
if __name__=='__main__':main()
