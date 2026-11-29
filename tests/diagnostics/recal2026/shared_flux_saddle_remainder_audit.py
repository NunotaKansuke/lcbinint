"""Replay existing high and low references after saddle remainder change."""
import os,json,hashlib,argparse
from pathlib import Path
from .probe_build import activate

def main():
 cli=argparse.ArgumentParser();cli.add_argument('--output',default='shared-flux-saddle-quadrature-remainder-v1');args=cli.parse_args();lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');out=b/args.output;out.mkdir(exist_ok=False);rows=[]
 for source in ['shared-flux-saddle-v1','shared-flux-saddle-resolution-v1','shared-flux-saddle-newgeometry-v1','shared-flux-saddle-newgeometry-v2','shared-flux-saddle-perturbed-v1','shared-flux-low-resolution-v1']:
  for old in json.load(open(b/source/'summary.json'))['rows']:
   i=old['input'];k=old['nbin'];c=old['c'];opts=lc.Options(source_bins=k,max_source_bins=k,mode=1,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.);kwargs=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(c,0),options=opts)
   got=n.binary_flux_estimate(i['x'],i['y'],**kwargs);plain=n.binary_ray_shooting(i['x'],i['y'],**kwargs)
   assert plain==got['magnification']==old['magnification'];assert got['extra_map_evaluations']==0
   err=old['actual_error'];rows.append(dict(input={k:i[k] for k in ['s','q','x','y','rho']},c=c,nbin=k,reference=old['reference'],actual_error=err,before_ratio=old['indicator_over_error'],indicator_over_error=got['error_indicator']/err,source=source,**got))
 result=dict(rows=rows,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='175 previous and372 low-resolution comparisons, overlapping input/resolution cases; fixed-grid validation, no universal error bound')
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 for name,rr in [('previous',rows[:175]),('low',rows[175:])]:
  print(name,'max',max(r['indicator_over_error'] for r in rr),'newunder',[(r['input']['s'],r['c'],r['nbin'],r['before_ratio'],r['indicator_over_error']) for r in rr if r['indicator_over_error']<.989<=r['before_ratio']],flush=True)
if __name__=='__main__':main()
