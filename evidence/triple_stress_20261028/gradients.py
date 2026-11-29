"""Two step central differences of tighter same-engine values, all public columns."""
import sys,json,time,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'))
import lcbinint as lc
cases=json.loads((P/'cases.json').read_text());rows=[]
for i in [0,6,12,18,24,30,36,42,48,54,60,66,72,80,95,110,130,150,170,190]:
 c=cases[i];p=c['params'];t=c['epochs'][len(c['epochs'])//2]
 for limb in [0.,.5]:
  model=lc.LightCurve(lens='triple',param_type='vbm',ld_c=limb,options=lc.Options(finite_source_tol=0.,finite_source_reltol=1e-5))
  ref=lc.LightCurve(lens='triple',param_type='vbm',ld_c=limb,options=lc.Options(finite_source_tol=0.,finite_source_reltol=1e-8))
  g=model.info([t],p,with_gradient=True)
  row=dict(case=i,params=p,time=t,limb=limb,status=g.status.tolist(),valid=g.gradient_valid.tolist(),route=g.diagnostics['finite_source_method'].tolist(),checks=[])
  for j,k in enumerate(g.gradient_parameters):
   hs=[1e-4,3e-5];scale=max(abs(p[k]),.01) if k in ['rho','q','q2','s','sep2','tE'] else 1.
   estimates=[];statuses=[]
   for h0 in hs:
    h=h0*scale;pp=dict(p);pm=dict(p);pp[k]+=h;pm[k]-=h
    vp=ref.magnification([t],pp);vm=ref.magnification([t],pm)
    estimates.append(float((vp.magnifications[0]-vm.magnifications[0])/(2*h)));statuses+=vp.status.tolist()+vm.status.tolist()
   a=float(g.gradients[0,j]);stable=abs(estimates[0]-estimates[1])<=1e-3+2e-3*abs(estimates[1]);ok=abs(a-estimates[1])<=1e-3+2e-3*abs(estimates[1])
   row['checks'].append(dict(parameter=k,analytic=a,fd=estimates,steps=[h*scale for h in hs],stable=stable,agreement=ok,status=statuses))
  rows.append(row);(P/'gradients.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print(i,limb,[(z['parameter'],z['stable'],z['agreement']) for z in row['checks'] if not(z['stable'] and z['agreement'])],flush=True)
