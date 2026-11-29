from pathlib import Path
import sys,os,json
E=Path(__file__).resolve().parent
os.environ.update(JAX_ENABLE_X64='true',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TMPDIR=str(E),PYTHONDONTWRITEBYTECODE='1')
os.sched_setaffinity(0,{2});sys.meta_path=[f for f in sys.meta_path if '_editable' not in type(f).__module__];sys.path.insert(0,str(E/'build'))
import numpy as np
import lcbinint as lc
assert Path(lc.__file__).is_relative_to(E/'build')
params=dict(s=.5860467981775465,q=2.9795910469372738e-5,u0=4.2345762431841034e-7,alpha=2.22602246134627,rho=2.6295524980988746e-6,tE=2033.082239820582,t0=10068.977085148737)
epochs=np.array([10068.978004,10068.966367,10068.90835]);rows=[]

epochs=epochs[:1]
import VBMicrolensing
from scipy.integrate import quad
vb=VBMicrolensing.VBMicrolensing();rows=[]
for ld in [.6584]:
 c=lc.LightCurve(lens='binary',options=lc.Options(param_type='vbm',source_bins=80,max_source_bins=400,finite_source_tol=1e-3,finite_source_reltol=1e-3,finite_source_backend='algebraic_boundary'),limb_darkening=lc.LimbDarkening.linear(ld))
 actual=c(epochs,params,with_gradient=True,with_diagnostics=True)
 def reference(p,refined=False):
  geo=c.finite_source_geometry(epochs,p);out=[];vb.a1=ld;vb.a2=0.;vb.RelTol=3e-11 if refined else 1e-10
  for i in range(len(epochs)):
   args=[float(geo.separation[i]),float(np.asarray(geo.mass_ratio).reshape(-1)[0]),float(geo.source_x[i]),float(geo.source_y[i]),p['rho']];accuracy=3e-5 if refined else 1e-4
   full=vb.BinaryMag(*args,accuracy)
   if ld==0:out.append(full);continue
   target=3e-10 if refined else 2e-9
   integral,error=quad(lambda mu:(1-mu*mu)*vb.BinaryMag(*args[:4],p['rho']*np.sqrt(max(0.,1-mu*mu)),accuracy),0.,1.,epsabs=target*max(abs(full),1),epsrel=target,limit=500)
   assert error/max(abs(full),1)<1e-8
   out.append(((1-ld)*full+ld*integral)/(1-ld/3))
  return np.array(out)
 center=reference(params);center_tight=reference(params,True);delta=abs(center-center_tight)/np.maximum(abs(center_tight),1);print('REFERENCE',ld,center.tolist(),center_tight.tolist(),delta.tolist(),flush=True);assert np.all(delta<1e-8)
 for axis in ['q','s']:
  analytic=np.asarray(actual.gradients)[:,actual.gradient_parameters.index(axis)];steps=[]
  for fraction in [.001,.0003,.0001]:
   h=params[axis]*fraction;values=[];tight=[]
   for mult in [-2,-1,1,2]:
    changed=dict(params,**{axis:params[axis]+mult*h});values.append(reference(changed));tight.append(reference(changed,True))
   fd=(values[0]-8*values[1]+8*values[2]-values[3])/(12*h);fd_tight=(tight[0]-8*tight[1]+8*tight[2]-tight[3])/(12*h);scale=np.maximum.reduce([abs(fd_tight),abs(analytic),np.full(len(fd),1e-8)]);relative=abs(fd_tight-analytic)/scale;refine=abs(fd-fd_tight)/scale
   steps.append({'fraction':fraction,'fd':fd.tolist(),'fd_refined':fd_tight.tolist(),'relative_error':relative.tolist(),'reference_refinement':refine.tolist()})
  best=np.min([np.where(np.array(s['reference_refinement'])<2e-4,s['relative_error'],np.inf) for s in steps],axis=0);row={'ld':ld,'axis':axis,'analytic':analytic.tolist(),'value':np.asarray(actual.magnifications).tolist(),'reference_value':center_tight.tolist(),'reference_refinement':delta.tolist(),'gradient_valid':np.asarray(actual.gradient_valid).tolist(),'steps':steps,'best_step_error':best.tolist(),'passed':bool(np.all(best<2e-3))};rows.append(row);print(json.dumps(row),flush=True);(E/'thin-annulus-scaled-progress.json').write_text(json.dumps(rows,indent=2))
(E/'thin-annulus-scaled.json').write_text(json.dumps({'scope':'independent VBM uniform disks with scipy LD annulus integration finite-source fourth-order differences at the thin-image epoch whose lcbinint value reference did not converge, physical q/s, three steps and two reference precisions; gradients are analytic lcbinint candidates; VBM differences are diagnostic only','passed':all(r['passed'] for r in rows),'rows':rows},indent=2));assert all(r['passed'] for r in rows)
