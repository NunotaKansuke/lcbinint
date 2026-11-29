import sys,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'))
import lcbinint as lc
rows=[]
for i,c in enumerate(json.loads((P/'cases.json').read_text())):
 m=lc.LightCurve(lens='triple',param_type='vbm',ld_c=c['limb'],options=lc.Options(finite_source_tol=0.,finite_source_reltol=c['rtol']));p=c['params'];ts=c['epochs']
 a=m.magnification(ts,p,with_gradient=True);b=m.magnification(ts[::-1],p,with_gradient=True)
 err=float(np.max(np.abs(a.magnifications/b.magnifications[::-1]-1)))
 row=dict(case=i,max_relative_value_difference=err,failed_status=int(np.count_nonzero(a.status)+np.count_nonzero(b.status)),invalid=int(np.count_nonzero(~a.gradient_valid)+np.count_nonzero(~b.gradient_valid)),max_scaled_gradient_difference=float(np.max(np.abs(a.gradients-b.gradients[::-1])/(1+np.abs(a.gradients)))))
 rows.append(row);(P/'invariance.json').write_text(json.dumps(rows,indent=2));print(i,err,row['failed_status'],row['invalid'],flush=True)
