"""Matched profile-level fixed oracle, square adaptive and directional adaptive."""
import os,json,time,statistics,hashlib,argparse
from pathlib import Path
from .probe_build import activate

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--output",default="directional-adaptive-profile-cost-v1");parser.add_argument("--source",default="directional-adaptive-cost-v1");args=parser.parse_args()
 lc=activate();n=lc._lcbinint;root=Path('tests/diagnostics/results/recal2026');out=root/args.output;out.mkdir(exist_ok=False)
 rows=json.loads((root/args.source/'summary.json').read_text())['rows']
 os.environ.pop('LCBININT_DIAGNOSTIC_INTERIOR_BLOCKS',None);os.environ.pop('LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE',None)
 opts={k:lc.Options(source_bins=k,max_source_bins=k,mode=1,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.) for k in [16,32,64,128,256,512]}
 def call(r,mode):
  i=r['input'];kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0))
  if mode=='fixed':return n.binary_ray_shooting(i['x'],i['y'],**kw,options=opts[r['selected_bins']])
  return n.binary_adaptive_flux(i['x'],i['y'],**kw,initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'])['magnification']
 groups=[]
 for tol in [1e-3,1e-4]:
  for c in [0,.5,1]:
   selected=[r for r in rows if r['c']==c and r['tolerance']==tol];assert all(r['selected_bins'] is not None for r in selected)
   samples={m:[] for m in ['fixed','square','directional']}
   for repeat in range(7):
    for mode in (['fixed','square','directional'] if repeat%2==0 else ['directional','square','fixed']):
     if mode=='directional':os.environ['LCBININT_DIAGNOSTIC_DIRECTIONAL_ADAPTIVE']='1'
     else:os.environ.pop('LCBININT_DIAGNOSTIC_DIRECTIONAL_ADAPTIVE',None)
     start=time.perf_counter()
     for r in selected:call(r,mode)
     samples[mode].append(time.perf_counter()-start)
   med={k:statistics.median(v) for k,v in samples.items()};g=dict(tolerance=tol,c=c,count=len(selected),samples=samples,medians=med,directional_over_fixed=med['directional']/med['fixed'],directional_over_square=med['directional']/med['square']);groups.append(g);print(g,flush=True)
 (out/'summary.json').write_text(json.dumps(dict(groups=groups,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Matched scalar end-to-end, seven alternating batches. Fixed bins preselected by independent reference; selection expense excluded. Accuracy saved in directional-adaptive-cost-v1 and audit-v2, square unchanged checked by regression. One thread; no build during timing.'),indent=2))
if __name__=='__main__':main()
