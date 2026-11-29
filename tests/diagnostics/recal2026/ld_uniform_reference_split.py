"""Separate LD radial quadrature from binary disk-area geometry."""
import os,json,math,time
from pathlib import Path
import VBMicrolensing
from scipy.integrate import quad
from .probe_build import activate

def main():
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
 n=activate()._lcbinint;base=Path('tests/diagnostics/results/recal2026');saved=json.loads((base/'nested-ld-v5/summary.json').read_text());rows=[]
 for old in saved['rows'][:2]:
  r=old['input'];vbm=VBMicrolensing.VBMicrolensing();vbm.a1=0;vbm.Tol=1e-11;vbm.RelTol=1e-11;areas={}
  def reference(radius,budget):
   if radius not in areas:areas[radius]=math.pi*radius**2*float(vbm.BinaryMagDark(r['s'],r['q'],-r['x'],r['y'],radius,1e-11))
   return [areas[radius],math.pi*radius**2*1e-11]
  flux=math.pi*r['rho']**2*(1-.5/3);layer=n.LimbLayerIntegralState(r['rho'],.5,0,reference);t=time.perf_counter();a=layer.refine(flux*1e-9,1024)
  def integrand(u):
   t=1-u*u;radius=r['rho']*u*math.sqrt((2-u*u)*(1+t*t))
   return 2*u*t*reference(radius,0)[0] if radius>0 else 0.
  integral,err=quad(integrand,0,1,epsabs=flux*1e-9,epsrel=1e-10,limit=100)
  scipy_mu=(.5*reference(r['rho'],0)[0]+integral)/flux
  # Compare every native retained-radius area directly with uniform VBM.
  trace=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=16)
  disks=n._nested_disk_area_from_trace(r['x'],r['y'],r['s'],1/r['q'],r['rho'],trace['boundary_diagnostics'],trace['centre_image_seeds']);disk_checks=[]
  budget=flux*1e-7/24
  for radius in sorted(areas):
   if radius<=0:continue
   got=disks.area(radius,budget)
   if got['target_met']:disk_checks.append(dict(radius=radius,area_error=got['area']-areas[radius],error_over_budget=abs(got['area']-areas[radius])/budget,estimated_error=got['estimated_area_error']))
   if len(disk_checks)>=32:break
  record=dict(input=r,uniform_layer=a,scipy_magnification=scipy_mu,scipy_indicator=err/flux,native_magnification=old['shared']['tight']['magnification'],layer_scipy_difference=abs(a['magnification']-scipy_mu),native_scipy_difference=abs(old['shared']['tight']['magnification']-scipy_mu),disk_checks=disk_checks,uniform_reference_calls=len(areas),seconds=time.perf_counter()-t);rows.append(record);print(r['s'],'radial disagreement',record['layer_scipy_difference'],'native difference',record['native_scipy_difference'],'disk worst',max(x['error_over_budget'] for x in disk_checks),flush=True)
 out=base/'ld-uniform-reference-split-v2';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,scope='Uniform VBM disk reference bypasses LD annulus cap; separate SciPy radial quadrature and disk checks; no formal reference certification'),indent=2)+'\n')
if __name__=='__main__':main()
