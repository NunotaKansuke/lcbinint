"""Retain independent VBM finite differences; refresh changed native only."""
import json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'))
import lcbinint as lc
rows=json.loads((P/'independent-gradients.json').read_text())
for row in rows:
 c=json.loads((P/'inputs'/(row['key']+'.json')).read_text());m=lc.LightCurve(lens='triple',param_type='vbm',options=lc.Options(finite_source_tol=0.,finite_source_reltol=c['rtol']));g=m.info([row['time']],c['params'],with_gradient=True)
 row.update(status=g.status.tolist(),valid=g.gradient_valid.tolist(),route=g.diagnostics['finite_source_method'].tolist())
 for j,check in enumerate(row['checks']):
  check['analytic']=float(g.gradients[0,j]);check['agreement']=abs(check['analytic']-check['fd']['Nopoly'][-1])<=check['budget']
(P/'independent-gradients-final.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print('checked',sum(len(r['checks'])for r in rows),'agree',sum(c['agreement']for r in rows for c in r['checks']),'valid',sum(r['valid']==[True]for r in rows))
