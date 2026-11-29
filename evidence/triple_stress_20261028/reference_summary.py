import json
from pathlib import Path
P=Path(__file__).resolve().parent;cases=json.loads((P/'cases.json').read_text());rows=[];fail=[]
for i,c in enumerate(cases):
 key=f'{i:04d}-{c["name"]}';refs={}
 for e in ['MultiPoly','NoPoly']:
  z=json.loads((P/'references'/(key+'-'+e+'.json')).read_text())
  if 'error' in z['result']:fail.append([key,e,z['result']['error']]);continue
  refs[e]=z
 if len(refs)<2:continue
 indices=refs['MultiPoly']['indices'];a=refs['MultiPoly']['result']['mu'];b=refs['NoPoly']['result']['mu']
 for j,k in enumerate(indices):
  row=dict(key=key,index=k,rtol=c['rtol'],reference_spread=abs(a[j]/b[j]-1),refs=[a[j],b[j]],native={})
  for e in ['value','gradient']:
   f=P/'rows'/(key+'-'+e+'.json')
   if f.exists():
    z=json.loads(f.read_text());mu=z['mu'][k];row['native'][e]=dict(mu=mu,status=z['status'][k],relative_error=max(abs(mu/a[j]-1),abs(mu/b[j]-1)))
  rows.append(row)
report=dict(points=len(rows),failures=fail,max_reference_spread=max(x['reference_spread'] for x in rows),above_requested=[x for x in rows if any(z['relative_error']>x['rtol'] for z in x['native'].values())],rows=rows)
(P/'reference-summary.json').write_text(json.dumps(report,indent=2));print('points',len(rows),'failures',len(fail),'max_ref_spread',report['max_reference_spread'],'above requested',len(report['above_requested']));print(json.dumps(report['above_requested'],indent=2))
