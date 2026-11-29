import json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable'not in str(f)];sys.path.insert(0,str(R/'build-triple-native'))
import lcbinint as lc
rows=[]
for old in json.loads((P/'independent-gradients.json').read_text()):
 c=json.loads((P/'inputs'/(old['key']+'.json')).read_text());m=lc.LightCurve(lens='triple',param_type='vbm',options=lc.Options(finite_source_tol=0.,finite_source_reltol=1e-6));g=m.info([old['time']],c['params'],with_gradient=True)
 rows.append(dict(key=old['key'],status=g.status.tolist(),valid=g.gradient_valid.tolist(),mu=g.magnifications.tolist(),diagnostics={k:np.asarray(v).tolist()for k,v in g.diagnostics.items()if k in ['stop','error_estimate','value_converged','support_certified','node_evaluations','finite_source_method']}))
(P/'strict-final.json').write_text(json.dumps(rows,indent=2));print([(r['key'],r['status'],r['diagnostics']['stop'])for r in rows])
