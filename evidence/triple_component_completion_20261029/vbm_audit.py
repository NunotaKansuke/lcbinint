import json,collections
from pathlib import Path
D=Path(__file__).resolve().parent;H=D/'holdout';status=json.loads((H/'status.json').read_text());assert status['completed']==status['total']==208
truth={}
refs=json.loads((H/'independent-green.json').read_text())
for i in range(0,24,3):truth[i,2]=[float(r['mu'])for r in refs if r['case']==i]
for i,case in [(24,439),(25,499)]:
 ref=json.loads((D/f'{case:04d}-green.json').read_text())
 for j in range(5):truth[i,j]=[float(r['mu'])for r in ref['values']if r['index']==j and r['nodes']>=64]
counts={};comparisons=[];gate=[];native=[]
for engine in ['SinglePoly','MultiPoly','NoPoly']:
 for tight in [False,True]:
  count=collections.Counter()
  for i in range(26):
   r=json.loads((H/'rows'/f'{i:04d}-{engine}{"-tight"if tight else""}.json').read_text());count[r['classification']+(':'+str(r['returncode'])if 'returncode'in r else'')]+=1
   if r['classification']=='ok':
    c=json.loads((H/'inputs'/f'{i:04d}{"-tight"if tight else""}.json').read_text())
    errors=[max(abs(r['mu'][j]/v-1)for v in vs)/c['rtol']for (k,j),vs in truth.items()if k==i]
    if errors:comparisons.append(dict(case=i,engine=engine,tight=tight,maximum_error_over_requested=max(errors),points=len(errors)))
  counts[engine+(' tight'if tight else' normal')]=count
for i in range(26):
 refs=[json.loads((H/'rows'/f'{i:04d}-{engine}-tight.json').read_text())for engine in ['MultiPoly','NoPoly']]
 if any(r['classification']!='ok'for r in refs):gate.append(dict(case=i,accepted=False,reason='reference_curve_failure'));continue
 for j in range(5):
  vs=[r['mu'][j]for r in refs]
  if max(vs)/min(vs)-1>2e-8:gate.append(dict(case=i,index=j,accepted=False,reason='reference_disagreement'));continue
  gate.append(dict(case=i,index=j,accepted=True,values=vs))
  c=json.loads((H/'inputs'/f'{i:04d}.json').read_text())
  for e in ['value','gradient']:
   r=json.loads((H/'accepted-rows'/f'{i:04d}-{e}.json').read_text());assert r['classification']=='ok'
   native.append(dict(case=i,index=j,engine=e,error_over_requested=max(abs(r['mu'][j]/v-1)for v in vs)/c['rtol']))
out=dict(curves=26,new_curves=24,counts=counts,independent_value_comparisons=comparisons,independent_exceedances=[r for r in comparisons if r['maximum_error_over_requested']>1],dual_tight_reference_gate=gate,native_dual_tight_comparisons=native,native_dual_tight_exceedances=[r for r in native if r['error_over_requested']>1],note='Python VBM outputs have no reported inner error; tight MP/NP agreement is an observational gate, not a proof.')
(D/'VBM_AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k not in ['dual_tight_reference_gate','native_dual_tight_comparisons','independent_value_comparisons']},indent=2))
