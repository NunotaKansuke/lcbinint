from pathlib import Path
import os,sys,json,numpy as np
E=Path(__file__).resolve().parent;B=Path(os.environ.get('REVIEW_PACKAGE',str(E/'build')));sys.meta_path=[f for f in sys.meta_path if '_editable' not in type(f).__module__];sys.path.insert(0,str(B))
import lcbinint as lc
assert Path(lc.__file__).is_relative_to(B)
p=dict(s=1.0969276945030313,q=.00010573716122179744,t0=0.,tE=1.,u0=.0002088807679604192,alpha=0.,rho=.015630246022285084);t=[.00037639405005819387]
c=lc.LightCurve(options=lc.Options(caustic_bins=1400,coordinates='center_of_mass',nbin='auto'));g=c.finite_source_geometry(t,p);print('GEOMETRY',[(k,np.asarray(getattr(g,k)).tolist()) for k in ['source_x','source_y','separation','mass_ratio']],flush=True)
for grad in [False,True]:
 try:
  out=c(t,p,with_gradient=grad,with_diagnostics=True);print('RESULT',grad,out,flush=True);print('DIAGNOSTICS',out.diagnostics,flush=True)
 except Exception as ex:print('EXCEPTION',grad,repr(ex),flush=True)
