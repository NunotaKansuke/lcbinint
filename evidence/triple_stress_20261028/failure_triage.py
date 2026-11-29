import sys,json,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'))
import lcbinint as lc
rows=[]
for failure in sorted((P/'rows').glob('*-gradient.failed.json')):
 key=failure.name.removesuffix('-gradient.failed.json')
 c=json.loads((P/'inputs'/(key+'.json')).read_text());m=lc.LightCurve(lens='triple',param_type='vbm',ld_c=c['limb'],options=lc.Options(finite_source_tol=0.,finite_source_reltol=c['rtol']))
 raw=m._native._evaluate_algebraic_boundary(np.array(c['epochs']),c['params'],0.,c['rtol'],True,True)
 for i,(mu,stop) in enumerate(zip(raw['mu'],raw['stop'])):
  if not math.isfinite(mu):
   z=dict(key=key,index=i,time=c['epochs'][i],raw={k:np.asarray(v).tolist() if hasattr(v,'__len__') and not isinstance(v,str) else v for k,v in raw.items()});rows.append(z);print(key,i,stop,flush=True)
(P/'failure-triage.json').write_text(json.dumps(rows,indent=2))
