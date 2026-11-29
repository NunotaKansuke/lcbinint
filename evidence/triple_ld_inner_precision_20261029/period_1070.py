import sys,json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;c=json.loads((D.parent/'triple_event_precision_20261029/inputs/1070.json').read_text());sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable'not in str(f)];sys.path.insert(0,str(Path(sys.argv[1]).resolve()));import lcbinint as lc
p=c['params'];ts=np.asarray(c['epochs']);m=lc.LightCurve(lens='triple',param_type='vbm',ld_c=c['limb'],options=lc.Options(finite_source_tol=0.,finite_source_reltol=c['rtol']));a=m.magnification(ts,p,with_gradient=True);rows=[]
for name,t,par in [('period',ts,dict(p,alpha=p['alpha']+2*np.pi,ang=p['ang']+2*np.pi)),('shift',ts+7,dict(p,t0=p['t0']+7))]:
 b=m.magnification(t,par,with_gradient=True);rows.append(dict(name=name,base=a.gradients.tolist(),other=b.gradients.tolist(),parameters=list(a.gradient_parameters),maximum_scaled=float(np.max(abs(b.gradients-a.gradients)/(1+abs(a.gradients))))))
print(json.dumps(dict(native_sha256=hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest(),rows=rows),indent=2))
