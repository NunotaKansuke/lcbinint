"""Post-timing targeted check of any requested-relative-tolerance disagreement."""
import json,sys,math,os,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent.parent
os.sched_setaffinity(0,{0})
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)]
sys.path.insert(0,str(R/'build-triple-native'))
import lcbinint as lc
import VBMicrolensing as V
from lcbinint.algebraic_boundary import lightcurve_value
raw=json.loads((P/'results.json').read_text());report=dict(status='RUNNING',rows=[])
def save():(P/'accuracy-audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
compact=json.loads((P/'compact-results.json').read_text())
for rr,cc in zip(raw['rows'],compact['rows']):
 assert rr['condition']==cc['condition']
 rr['engines'].update({'compact_'+k:v for k,v in cc['engines'].items()})
seen=set()
for row in raw['rows']:
 c=row['condition'];eng=row['engines']
 if 'value' not in eng or 'SinglePoly'not in eng:continue
 a=np.asarray(eng['value']['output']['mu']);b=np.asarray(eng['SinglePoly']['output']['mu'])
 g=np.asarray(eng['gradient']['output']['mu']) if 'gradient' in eng else a
 errors=[abs(np.asarray(v['output']['mu'])/b-1) for k,v in eng.items() if k in ['value','gradient','compact_value','compact_gradient']]
 indices=np.where(np.maximum.reduce(errors)>c['rtol'])[0]
 for i in indices:
  x=float(np.linspace(c['xmin'],c['xmax'],c['n'])[i]);key=(x,c['y'],c['rho'],c['limb'])
  if key in seen:continue
  seen.add(key)
  p=dict(t0=0.,u0=-c['y'],tE=1.,alpha=0.,s=1.,q=.2/.72,q2=.08/.72,sep2=math.hypot(.4,.6),ang=math.atan2(.6,-.4),rho=c['rho']);t=[.2/.92-x]
  z=dict(input=dict(x=x,y=c['y'],rho=c['rho'],limb=c['limb']),original_condition=c,index=int(i),original={k:v['output']['mu'][i] for k,v in eng.items()},checks=[])
  report['rows'].append(z)
  for tol in [c['rtol'],1e-6,1e-7]:
   model=lc.LightCurve(lens='triple',param_type='vbm',options=lc.Options(finite_source_backend='algebraic_boundary',finite_source_tol=0.,finite_source_reltol=tol),ld_c=c['limb'])
   for gradient in [False,True]:
    out=lightcurve_value(model,t,p,with_gradient=gradient)
    z['checks'].append(dict(engine='gradient'if gradient else'value',rtol=tol,mu=float(out['mu'][0]),estimated_error=float(out['error_estimate'][0]),value_converged=bool(out['value_converged'][0]),support=bool(out['support_certified'][0]),method=int(out['finite_source_method'][0])))
   for name in ['Singlepoly','Multipoly']:
    v=V.VBMicrolensing();v.SetMethod(getattr(v.Method,name));v.Tol=0.;v.RelTol=tol;v.a1=c['limb'];v.a2=0.;v.SetLDprofile(v.LDlinear)
    vp=[0.,math.log(p['q']),p['u0'],0.,math.log(p['rho']),0.,0.,math.log(p['sep2']),math.log(p['q2']),p['ang']]
    z['checks'].append(dict(engine=name,rtol=tol,mu=float(v.TripleLightCurve(vp,t)[0][0])))
   save()
  print('audited',key,flush=True)
report['status']='COMPLETE';save()
