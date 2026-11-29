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

import VBMicrolensing
vb=VBMicrolensing.VBMicrolensing();vb.Tol=vb.RelTol=1e-10
for ld in [0.,.6584]:
 for tol in [1e-3,1e-6,1e-7]:
  c=lc.LightCurve(lens='binary',options=lc.Options(param_type='vbm',source_bins=80,max_source_bins=400,finite_source_tol=tol,finite_source_reltol=tol,finite_source_backend='algebraic_boundary'),limb_darkening=lc.LimbDarkening.linear(ld))
  for grad in [False,True]:
   try:
    out=c(epochs[:1],params,with_gradient=grad,with_diagnostics=True);print('LC',ld,tol,grad,np.asarray(out.magnifications).tolist(),np.asarray(out.value_converged).tolist(),out.diagnostics['stop'],flush=True)
   except Exception as err:print('LC ERROR',ld,tol,grad,str(err),flush=True)
 c=lc.LightCurve(options=lc.Options(param_type='vbm'));geo=c.finite_source_geometry(epochs[:1],params);print('GEO',float(geo.separation[0]),np.asarray(geo.mass_ratio).tolist(),float(geo.source_x[0]),float(geo.source_y[0]),flush=True)
 args=[float(geo.separation[0]),float(np.asarray(geo.mass_ratio).reshape(-1)[0]),float(geo.source_x[0]),float(geo.source_y[0]),params['rho']]
 for a in [1e-8,1e-10]:
  try:print('VBM',ld,a,vb.BinaryMag(*args,a) if ld==0 else vb.BinaryMagDark(*args,ld,a),flush=True)
  except Exception as err:print('VBM ERROR',repr(err),flush=True)
