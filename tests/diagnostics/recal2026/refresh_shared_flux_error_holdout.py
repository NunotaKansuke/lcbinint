"""Refresh native model against preserved independently checked references."""
import os,json,hashlib,argparse
from pathlib import Path
from .probe_build import activate

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--output",default="shared-flux-error-holdout-v10");cli=parser.parse_args()
 for k in list(os.environ):
  if k.startswith('LCBININT_') and k!='LCBININT_PROBE_BUILD':os.environ.pop(k)
 lc=activate();n=lc._lcbinint;base=Path('tests/diagnostics/results/recal2026');source=base/'shared-flux-error-holdout-v1/summary.json';saved=json.loads(source.read_text());rows=[]
 for old in saved['rows']:
  r=old['input'];c=old['c'];bins=old['nbin'];opts=lc.Options(source_bins=bins,mode=1,max_source_bins=bins,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
  args=dict(s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=n.LimbDarkening(c,0),options=opts)
  plain=n.binary_ray_shooting(r['x'],r['y'],**args);got=n.binary_flux_estimate(r['x'],r['y'],**args)
  assert plain==got['magnification'] and got['extra_map_evaluations']==0
  row={k:old[k] for k in ('input','c','nbin','reference','reference_stability','reference_quad_indicator')};error=abs(plain-old['reference']);row.update(got);row.update(actual_error=error,indicator_over_error=got['error_indicator']/error);rows.append(row)
 out=base/cli.output;out.mkdir(exist_ok=False);result=dict(rows=rows,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),reference_artifact=str(source),reference_artifact_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),scope='New native result against preserved uniform-VBM/SciPy reference with its numerical stability evidence. No new reference approximation or acceptance criterion.')
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 print('holdout ratios',min(r['indicator_over_error'] for r in rows),max(r['indicator_over_error'] for r in rows),'below',sum(r['indicator_over_error']<1 for r in rows))
 print('false 1e-5 predictions',sum(r['error_indicator']<=1e-5<r['actual_error'] for r in rows))
 for r in rows:
  if r['indicator_over_error']<1:print('below',r['input']['s'],r['c'],r['nbin'],r['actual_error'],r['error_indicator'],r['outer_fallbacks'])
if __name__=='__main__':main()
