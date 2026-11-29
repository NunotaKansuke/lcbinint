"""Fixed low-resolution probes; no production convergence ladder."""
import os,json,hashlib,time,argparse
from pathlib import Path
from .probe_build import activate

def main():
 cli=argparse.ArgumentParser();cli.add_argument('--output',default='shared-flux-low-resolution-v1');args=cli.parse_args()
 lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');out=b/args.output;out.mkdir(exist_ok=False);profiles={}
 for name in ['shared-flux-saddle-v1','shared-flux-saddle-newgeometry-v1','shared-flux-saddle-newgeometry-v2','shared-flux-saddle-perturbed-v1']:
  for r in json.load(open(b/name/'summary.json'))['rows']:
   i=r['input'];key=tuple(i[k] for k in ['s','q','x','y','rho'])+(r['c'],);profiles[key]=r
 rows=[];started=time.perf_counter()
 for old in profiles.values():
  i=old['input'];c=old['c']
  for bins in [16,24,32,48,64,96]:
   opts=lc.Options(source_bins=bins,mode=1,max_source_bins=bins,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
   kwargs=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(c,0),options=opts)
   os.environ['LCBININT_DIAGNOSTIC_DISABLE_SADDLE']='1';before=n.binary_flux_estimate(i['x'],i['y'],**kwargs)
   os.environ.pop('LCBININT_DIAGNOSTIC_DISABLE_SADDLE',None);got=n.binary_flux_estimate(i['x'],i['y'],**kwargs);plain=n.binary_ray_shooting(i['x'],i['y'],**kwargs)
   assert plain==got['magnification']==before['magnification'];assert got['extra_map_evaluations']==0
   err=abs(plain-old['reference']);rows.append(dict(input={k:i[k] for k in ['s','q','x','y','rho']},c=c,nbin=bins,reference=old['reference'],actual_error=err,indicator_over_error=got['error_indicator']/err,before_ratio=before['error_indicator']/err,**got))
 result=dict(rows=rows,profiles=len(profiles),seconds=time.perf_counter()-started,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Fixed-grid validation at16,24,32,48,64,96 using saved independent numerical references. Not runtime adaptive refinement.')
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 for bins in [16,24,32,48,64,96]:
  rr=[r for r in rows if r['nbin']==bins];ratio=[r['indicator_over_error'] for r in rr]
  print(bins,len(rr),'min/max',min(ratio),max(ratio),'under>1.1%',sum(v<.989 for v in ratio),'newunder',sum(r['indicator_over_error']<.989<=r['before_ratio'] for r in rr),'over2',sum(v>=2 for v in ratio),'changed',sum(r['before_ratio']!=r['indicator_over_error'] for r in rr),flush=True)
if __name__=='__main__':main()
