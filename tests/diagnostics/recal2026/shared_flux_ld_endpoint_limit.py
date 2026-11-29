"""c=1 limit: independently referenced LD flux is linear in c before normalization."""
import os,json,math,hashlib,argparse
from pathlib import Path
from .probe_build import activate

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--output",default="shared-flux-ld-endpoint-limit-v2");cli=parser.parse_args()
 for k in list(os.environ):
  if k.startswith('LCBININT_') and k!='LCBININT_PROBE_BUILD':os.environ.pop(k)
 lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');source=b/'shared-flux-error-holdout-v1/summary.json';saved=json.loads(source.read_text())['rows'];rows=[]
 for old in saved:
  if old['c']!=.8:continue
  r=old['input'];uniform=next(v for v in saved if v['c']==0 and v['nbin']==old['nbin'] and v['input']['s']==r['s'])
  # F(c)/pi*rho^2=(1-c)*mu_uniform+c*F_sqrt/pi*rho^2.
  ref=1.5*((1-.8/3)*old['reference']-.2*uniform['reference'])/.8
  stability=1.5*((1-.8/3)*old['reference_stability']+.2*uniform['reference_stability'])/.8
  bins=old['nbin'];opts=lc.Options(source_bins=bins,mode=1,max_source_bins=bins,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
  args=dict(s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=n.LimbDarkening(1,0),options=opts)
  got=n.binary_flux_estimate(r['x'],r['y'],**args);plain=n.binary_ray_shooting(r['x'],r['y'],**args);assert plain==got['magnification'] and got['extra_map_evaluations']==0
  err=abs(plain-ref);rows.append(dict(input=r,nbin=bins,c=1,reference=ref,reference_stability=stability,actual_error=err,indicator_over_error=got['error_indicator']/err,**got))
 out=b/cli.output;out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,reference_source=str(source),reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Six additional LD-coefficient limit checks; existing three geometries, not new-geometry holdout'),indent=2));print('c=1',[(v['input']['s'],v['nbin'],v['indicator_over_error']) for v in rows])
if __name__=='__main__':main()
