"""Fresh geometries and LD strengths, using independent uniform VBM references."""
import os,json,time,math,hashlib
from pathlib import Path
import VBMicrolensing
from scipy.integrate import quad
from .probe_build import activate

def main():
 for k in list(os.environ):
  if k.startswith('LCBININT_') and k!='LCBININT_PROBE_BUILD':os.environ.pop(k)
 lc=activate();n=lc._lcbinint;base=Path('tests/diagnostics/results/recal2026');saved=json.loads((base/'adaptive-image-area-holdout-v4/summary.json').read_text())['rows'];rows=[]
 for index in (1,5,8):
  r=saved[index];vbm=VBMicrolensing.VBMicrolensing();vbm.a1=0;vbm.Tol=1e-11;vbm.RelTol=1e-11;cache={}
  def area(radius):
   if radius not in cache:cache[radius]=math.pi*radius**2*vbm.BinaryMagDark(r['s'],r['q'],-r['x'],r['y'],radius,1e-11)
   return cache[radius]
  outer=area(r['rho']);t=time.perf_counter()
  for c in (0.,.2,.8):
   norm=math.pi*r['rho']**2*(1-c/3)
   if c:
    def integrand(u):
     t=1-u*u;radius=r['rho']*u*math.sqrt((2-u*u)*(1+t*t));return 4*c*u*t*area(radius)
    val,err=quad(integrand,0,1,epsabs=norm*1e-9,epsrel=1e-10,limit=150)
    val2,err2=quad(integrand,0,1,epsabs=norm*1e-10,epsrel=1e-11,limit=150)
    ref=((1-c)*outer+val2)/norm;stability=abs(val-val2)/norm
   else:ref=r['references'][-1];err2=0;stability=r['reference_stability']
   for bins in (128,512):
    options=lc.Options(source_bins=bins,mode=1,max_source_bins=bins,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
    args=dict(s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=n.LimbDarkening(c,0),options=options)
    plain=n.binary_ray_shooting(r['x'],r['y'],**args);got=n.binary_flux_estimate(r['x'],r['y'],**args)
    assert got['magnification']==plain and got['extra_map_evaluations']==0
    error=abs(plain-ref);rows.append(dict(input=r,c=c,nbin=bins,reference=ref,reference_stability=stability,reference_quad_indicator=err2/norm,actual_error=error,indicator_over_error=got['error_indicator']/error,**got))
   print('holdout',index,c,'reference stability',stability,'ratios',[v['indicator_over_error'] for v in rows[-2:]],flush=True)
  print('geometry seconds',time.perf_counter()-t,'reference radii',len(cache),flush=True)
 out=base/'shared-flux-error-holdout-v2';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Three fresh geometries, c=0,.2,.8, two fixed grids. Uniform VBM plus SciPy reference; numerical stability checks are validation only, not runtime convergence acceptance.'),indent=2)+'\n')
if __name__=='__main__':main()
