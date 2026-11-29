"""Independent contour finite differences for formerly failing uniform epochs."""
import sys,json,math,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'))
import lcbinint as lc
import VBMicrolensing as V
rows=[]
def vp(p):return [math.log(p[k]) if k in ['s','q','rho','tE','sep2','q2'] else p[k] for k in ['s','q','u0','alpha','rho','tE','t0','sep2','q2','ang']]
for f in sorted((P/'rows').glob('*-gradient.failed.json')):
 c=json.loads(f.read_text())['condition'];key=f.name.removesuffix('-gradient.failed.json')
 failed=[r for r in json.loads((P/'failure-triage.json').read_text()) if r['key']==key];t=failed[0]['time'];p=c['params']
 m=lc.LightCurve(lens='triple',param_type='vbm',options=lc.Options(finite_source_tol=0.,finite_source_reltol=c["rtol"]))
 g=m.info([t],p,with_gradient=True);z=dict(key=key,time=t,status=g.status.tolist(),valid=g.gradient_valid.tolist(),route=g.diagnostics['finite_source_method'].tolist(),checks=[])
 engines={}
 for e in ['Multipoly','Nopoly']:
  v=V.VBMicrolensing();v.SetMethod(getattr(v.Method,e));v.Tol=0.;v.RelTol=1e-9;v.a1=0.;v.a2=0.;v.SetLDprofile(v.LDlinear);engines[e]=v
 for j,k in enumerate(g.gradient_parameters):
  scale=max(abs(p[k]),1e-4) if k in ['s','q','q2','sep2','rho','tE'] else 1.
  estimates={}
  for e,v in engines.items():
   est=[]
   for h0 in [3e-4,1e-4,3e-5]:
    h=h0*scale;pp=dict(p);pm=dict(p);pp[k]+=h;pm[k]-=h
    a=v.TripleLightCurve(vp(pp),[t])[0][0];b=v.TripleLightCurve(vp(pm),[t])[0][0];est.append((a-b)/(2*h))
   estimates[e]=est
  a=float(g.gradients[0,j]);target=estimates['Nopoly'][-1];budget=1e-3+3e-3*abs(target)
  stable=max(abs(x-target) for values in estimates.values() for x in values[-2:])<=budget
  z['checks'].append(dict(parameter=k,analytic=a,fd=estimates,stable=stable,agreement=abs(a-target)<=budget,budget=budget))
 rows.append(z);(P/'independent-gradients.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print(key,z['status'],[(q['parameter'],q['stable'],q['agreement'])for q in z['checks'] if not(q['stable']and q['agreement'])],flush=True)
