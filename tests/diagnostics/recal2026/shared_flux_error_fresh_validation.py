"""Three unused geometry inputs; independent uniform-VBM/SciPy LD references."""
import os,json,time,math,hashlib,warnings,argparse
from pathlib import Path
import VBMicrolensing
from scipy.integrate import quad,IntegrationWarning
from .probe_build import activate

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--output",default="shared-flux-error-fresh-v1");parser.add_argument("--indices",default="0,3,6");parser.add_argument("--bins",default="128,512");parser.add_argument("--compare-previous",action="store_true");parser.add_argument("--compare-flag",action="append",default=[]);parser.add_argument("--source",default="tests/diagnostics/results/recal2026/adaptive-image-area-holdout-v4/summary.json");cli=parser.parse_args()
 indices=tuple(map(int,cli.indices.split(",")))
 for k in list(os.environ):
  if k.startswith('LCBININT_') and k!='LCBININT_PROBE_BUILD':os.environ.pop(k)
 lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');source=Path(cli.source);saved=json.loads(source.read_text())['rows'];rows=[]
 out=b/cli.output;out.mkdir(exist_ok=False);warnings_seen=[]
 def checkpoint():
  (out/'summary.json').write_text(json.dumps(dict(rows=rows,reference_input_source=str(source),reference_input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),reference_warnings=warnings_seen,scope=f'Geometry inputs {indices}, uniform and linear c=.5/1. Independent uniform VBM areas and SciPy radial quadrature; validation only.'),indent=2)+'\n')
 for index in indices:
  r=saved[index];vbm=VBMicrolensing.VBMicrolensing();vbm.a1=0;vbm.Tol=1e-11;vbm.RelTol=1e-11;cache={};start=time.perf_counter();A=math.pi*r['rho']**2
  def area(radius):
   if radius not in cache:cache[radius]=math.pi*radius**2*vbm.BinaryMagDark(r['s'],r['q'],-r['x'],r['y'],radius,1e-11)
   return cache[radius]
  outer=area(r['rho'])
  def integrand(u):
   t=1-u*u;radius=r['rho']*u*math.sqrt((2-u*u)*(1+t*t));return 4*u*t*area(radius)
  with warnings.catch_warnings(record=True) as captured:
   warnings.simplefilter('always',IntegrationWarning)
   first,err=quad(integrand,0,1,epsabs=A*1e-9,epsrel=1e-10,limit=150)
   final,err2=quad(integrand,0,1,epsabs=A*1e-10,epsrel=1e-11,limit=150)
   warnings_seen.extend(dict(index=index,message=str(w.message)) for w in captured)
  for c in (0.,.5,1.):
   norm=A*(1-c/3);ref=((1-c)*outer+c*final)/norm;stability=(c*abs(first-final)+(1-c)*A*abs(outer/A-r['references'][-1]))/norm
   for bins in map(int,cli.bins.split(",")):
    opts=lc.Options(source_bins=bins,mode=1,max_source_bins=bins,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
    args=dict(s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=n.LimbDarkening(c,0),options=opts)
    plain=n.binary_ray_shooting(r['x'],r['y'],**args);got=n.binary_flux_estimate(r['x'],r['y'],**args);assert plain==got['magnification'] and got['extra_map_evaluations']==0
    before=None
    if cli.compare_previous:
     for flag in (cli.compare_flag or ['LCBININT_DIAGNOSTIC_LEGACY_PHASE_RANGE','LCBININT_DIAGNOSTIC_LEGACY_CLOSED_GAP']):os.environ[flag]='1'
     before=n.binary_flux_estimate(r['x'],r['y'],**args)
     for flag in (cli.compare_flag or ['LCBININT_DIAGNOSTIC_LEGACY_PHASE_RANGE','LCBININT_DIAGNOSTIC_LEGACY_CLOSED_GAP']):os.environ.pop(flag,None)
     assert before['magnification']==plain
    error=abs(plain-ref);rows.append(dict(input=r,c=c,nbin=bins,reference=ref,before_estimate=None if before is None else before['error_indicator'],reference_stability=stability,reference_quad_indicator=c*err2/norm,reference_uniform_tolerance=1e-11,actual_error=error,indicator_over_error=got['error_indicator']/error,**got));checkpoint()
   print('fresh',index,c,'ref stability',stability,'ratios',[v['indicator_over_error'] for v in [v for v in rows if v['c']==c and v['input']==r]],flush=True)
  print('reference/native seconds',time.perf_counter()-start,'radii',len(cache),flush=True)
if __name__=='__main__':main()
