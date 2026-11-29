"""Additional fixed resolutions, saved independent references, no runtime ladder."""
import json,hashlib,argparse
from pathlib import Path
from .probe_build import activate

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--output",default="shared-flux-junction-resolution-v1");cli=parser.parse_args()
 lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');saved=json.load(open(b/'shared-flux-error-fresh-v1/summary.json'))['rows'];rows=[]
 for old in saved:
  if old['nbin']!=128:continue
  r=old['input']
  for bins in [96,192,384]:
   opts=lc.Options(source_bins=bins,mode=1,max_source_bins=bins,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
   args=dict(s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=n.LimbDarkening(old['c'],0),options=opts)
   got=n.binary_flux_estimate(r['x'],r['y'],**args);plain=n.binary_ray_shooting(r['x'],r['y'],**args)
   assert plain==got['magnification'] and got['extra_map_evaluations']==0
   error=abs(plain-old['reference']);rows.append(dict(input={k:r[k] for k in ['s','q','x','y','rho']},c=old['c'],nbin=bins,reference=old['reference'],actual_error=error,indicator_over_error=got['error_indicator']/error,**got))
 out=b/cli.output;out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='27 additional resolution combinations; same three fresh geometries and saved independent references, not new geometry'),indent=2)+'\n')
 print('min',min(r['indicator_over_error'] for r in rows),'max',max(r['indicator_over_error'] for r in rows));print('under',[(r['input']['s'],r['c'],r['nbin'],r['indicator_over_error']) for r in rows if r['indicator_over_error']<.989])
if __name__=='__main__':main()
