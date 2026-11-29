from pathlib import Path
import sys,os,json
E=Path(__file__).resolve().parent
os.environ.update(JAX_ENABLE_X64='true',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TMPDIR=str(E),PYTHONDONTWRITEBYTECODE='1')
os.sched_setaffinity(0,{0});sys.meta_path=[f for f in sys.meta_path if '_editable' not in type(f).__module__];sys.path.insert(0,str(E/'build'))
import numpy as np
import lcbinint as lc
assert Path(lc.__file__).is_relative_to(E/'build')
params=dict(s=.5860467981775465,q=2.9795910469372738e-5,u0=4.2345762431841034e-7,alpha=2.22602246134627,rho=2.6295524980988746e-6,tE=2033.082239820582,t0=10068.977085148737)
epochs=np.array([10068.978004,10068.966367,10068.90835]);rows=[]
for ld in [0.,.6584]:
 def model(tol):return lc.LightCurve(lens='binary',options=lc.Options(param_type='vbm',source_bins=80,max_source_bins=400,finite_source_tol=tol,finite_source_reltol=tol,finite_source_backend='algebraic_boundary'),limb_darkening=lc.LimbDarkening.linear(ld))
 actual=model(1e-3)(epochs,params,with_gradient=True,with_diagnostics=True);ref=model(1e-7)
 for axis in ['q','s']:
  analytic=np.asarray(actual.gradients)[:,actual.gradient_parameters.index(axis)];steps=[]
  for fraction in [.001,.0003,.0001]:
   h=params[axis]*fraction;values=[];converged=[]
   for mult in [-2,-1,1,2]:
    sample=ref(epochs,dict(params,**{axis:params[axis]+mult*h}));values.append(np.asarray(sample.magnifications));converged.append(np.asarray(sample.value_converged))
   fd=(values[0]-8*values[1]+8*values[2]-values[3])/(12*h);relative=abs(fd-analytic)/np.maximum.reduce([abs(fd),abs(analytic),np.full(len(fd),1e-8)]);steps.append({'reference_converged':np.all(converged,axis=0).tolist(),'fraction':fraction,'fd':fd.tolist(),'relative_error':relative.tolist()})
  best=np.min([np.where(s['reference_converged'],s['relative_error'],np.inf) for s in steps],axis=0);row={'ld':ld,'axis':axis,'times':epochs.tolist(),'analytic':analytic.tolist(),'gradient_valid':np.asarray(actual.gradient_valid).tolist(),'steps':steps,'best_step_error':best.tolist(),'passed':bool(np.all(best<2e-3))};rows.append(row);print(json.dumps(row),flush=True)
  (E/'thin-qs-fd-progress.json').write_text(json.dumps(rows,indent=2))
(E/'thin-qs-fd.json').write_text(json.dumps({'scope':'supplementary COM mass/separation physical derivatives at three thin-image epochs, two LD settings; multistep fourth-order same-engine value differences; threshold unchanged 2e-3','passed':all(r['passed'] for r in rows),'rows':rows},indent=2));assert all(r['passed'] for r in rows)
