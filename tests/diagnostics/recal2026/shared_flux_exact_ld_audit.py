"""Replay all saved shared-flux references after removing linear-LD quantization."""
import json, hashlib, time, argparse
from pathlib import Path
from .probe_build import activate

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',default='shared-flux-exact-ld-v1');args=parser.parse_args()
 lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');out=b/args.output;out.mkdir(exist_ok=True)
 inputs=[r['input'] for r in json.loads((b/'nested-ld-v5/summary.json').read_text())['rows']]
 rows=[]
 for source in ['shared-flux-error-v14','shared-flux-error-holdout-v10','shared-flux-ld-endpoint-limit-v2','shared-flux-error-fresh-v1']:
  for old in json.loads((b/source/'summary.json').read_text())['rows']:
   r=old.get('input') or next(v for v in inputs if v['s']==old['s'] and v['q']==old['q'])
   opts=lc.Options(source_bins=old['nbin'],mode=1,max_source_bins=old['nbin'],point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
   args=dict(s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=n.LimbDarkening(old['c'],0),options=opts)
   got=n.binary_flux_estimate(r['x'],r['y'],**args);plain=n.binary_ray_shooting(r['x'],r['y'],**args)
   assert plain==got['magnification'] and got['extra_map_evaluations']==0 and got['brightness_table_remainder_indicator']==0
   if old['c']==0:assert plain==old['magnification']
   err=abs(plain-old['reference'])
   rows.append(dict(input={k:r[k] for k in ['s','q','x','y','rho']},c=old['c'],nbin=old['nbin'],reference=old['reference'],actual_error=err,indicator_over_error=got['error_indicator']/err,previous_ratio=old['indicator_over_error'],previous_magnification=old['magnification'],source=source,**got))
 result=dict(rows=rows,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='82 matched saved numerical references; analytic linear LD; no certified error bound')
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 for name,rr in [('all',rows),('LD',[r for r in rows if r['c']])]:
  ratios=sorted(r['indicator_over_error'] for r in rr);print(name,len(rr),'min',min(ratios),'max',max(ratios),'below',sum(v<1 for v in ratios),'thresholds',{t:sum(v>=t for v in ratios) for t in [1.1,1.5,2,3,4]},flush=True)
 print('worst',max(rows,key=lambda r:r['indicator_over_error']),flush=True)
if __name__=='__main__':main()
