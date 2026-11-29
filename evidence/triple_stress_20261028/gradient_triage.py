import sys,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'))
import lcbinint as lc
cases=json.loads((P/'cases.json').read_text());rows=[]
for idx,keys in [(95,['rho']),(170,['q','s'])]:
 c=cases[idx];p=c['params'];t=p['t0']
 for limb in [0.,.5]:
  for tol in [1e-4,1e-5,1e-6,1e-7,1e-8]:
   m=lc.LightCurve(lens='triple',param_type='vbm',ld_c=limb,options=lc.Options(finite_source_tol=0.,finite_source_reltol=tol));g=m.info([t],p,with_gradient=True)
   z=dict(case=idx,limb=limb,rtol=tol,status=g.status.tolist(),valid=g.gradient_valid.tolist(),route=g.diagnostics['finite_source_method'].tolist(),mu=g.magnifications.tolist(),checks=[])
   for k in keys:
    a=float(g.gradients[0,list(g.gradient_parameters).index(k)])
    for h0 in [1e-3,3e-4,1e-4,3e-5]:
     h=h0*max(abs(p[k]),.01);pp=dict(p);pm=dict(p);pp[k]+=h;pm[k]-=h
     vp=m.info([t],pp);vm=m.info([t],pm)
     z['checks'].append(dict(parameter=k,h=h,analytic=a,fd=float((vp.magnifications[0]-vm.magnifications[0])/(2*h)),status=vp.status.tolist()+vm.status.tolist(),routes=vp.diagnostics['finite_source_method'].tolist()+vm.diagnostics['finite_source_method'].tolist()))
   rows.append(z);(P/'gradient-triage.json').write_text(json.dumps(rows,indent=2));print(idx,limb,tol,z['status'],z['route'],[(x['parameter'],x['analytic'],x['fd'],x['status']) for x in z['checks'][-4:]],flush=True)
