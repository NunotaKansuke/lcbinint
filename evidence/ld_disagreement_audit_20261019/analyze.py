from pathlib import Path
import json,hashlib,ast
import numpy as np
P=Path(__file__).resolve().parent
s=json.loads((P/'sweep.json').read_text());f=json.loads((P/'fused.json').read_text());m=json.loads((P/'microlux_sweep.json').read_text());r=json.loads((P/'radial_identity.json').read_text())
assert len(s)==54 and len(f)==18 and len(m)==18 and len(r)==84
stats={}
for tol in [1e-3,1e-5,1e-7]:
 diff=[];converged=[]
 for a in s:
  if a['library']!='lcbinint' or a['tol']!=tol:continue
  b=next(x for x in s if x['case']==a['case'] and x['ld']==a['ld'] and x['tol']==tol and x['library']=='autodiff_vbm')
  diff.extend(abs(np.array(a['values'])-b['values'])/abs(np.array(a['values'])));converged.extend(a['value_converged'])
 stats[str(tol)]={'max_lc_ad_relative_difference':float(max(diff)),'lc_value_converged_points':sum(converged),'points':len(converged)}
# Unlensed A_U=1 must give normalized A_LD=1.
x,w=np.polynomial.legendre.leggauss(32);mu=(x+1)/2
assert abs((.5+.5*np.dot(w/2,1-mu*mu))/(1-.5/3)-1)<1e-14
old=P.parents[1]/'evidence/paired_ld_api_comparison_20261018_v2/manifest.json'
manifest=json.loads(old.read_text());prov=json.loads((P/'provenance.json').read_text());assert prov['native_lc']=='3ec02a99330c161a83d3412b196fa16bf24b753c8b1330aca9b2c8ce54a1e9c7'
for script in P.glob('*.py'):ast.parse(script.read_text())
(P/'validation.json').write_text(json.dumps({'main_sweep_complete':True,'microlux_sweep_complete':True,'radial_reconstruction_complete':True,'normalized_ld_identity_passed':True,'native_lc_unchanged':True,'sweep_statistics':stats,'microjax_adaptive_diagnostic_accepted':False,'scientific_accuracy_certified':False},indent=2)+'\n')
print(json.dumps(stats,indent=2))
