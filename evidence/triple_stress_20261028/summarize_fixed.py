import json,statistics
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;cases=json.loads((P/'cases.json').read_text());rows=[];failures=[];reference_rows=[];status_bad=[];invalid=[]
for i,c in enumerate(cases):
 key=f'{i:04d}-{c["name"]}';out={}
 for e in ['value','gradient']:
  f=P/'fixed-rows'/(key+'-'+e+'.json')
  if not f.exists():failures.append([key,e,'missing']);continue
  d=json.loads(f.read_text())
  if 'error' in d:failures.append([key,e,d['error']]);continue
  out[e]=d
  for j,v in enumerate(d['status']):
   if v:status_bad.append([key,e,j,v])
  if e=='gradient':
   for j,v in enumerate(d['gradient_valid']):
    if not v:invalid.append([key,j])
  for ref in ['MultiPoly','NoPoly']:
   r=json.loads((P/'references'/(key+'-'+ref+'.json')).read_text())
   if 'mu' not in r['result']:continue
   for j,k in enumerate(r['indices']):
    a=d['mu'][k];b=r['result']['mu'][j];reference_rows.append(dict(key=key,engine=e,index=k,reference=ref,error=abs(a/b-1),rtol=c['rtol']))
 if len(out)==2:
  a=np.array(out['value']['mu']);b=np.array(out['gradient']['mu']);row=dict(key=key,n=len(a),max_mode_difference=float(np.max(abs(a/b-1))),rtol=c['rtol'],route_mismatches=int(np.count_nonzero(np.array(out['value']['routes'])!=np.array(out['gradient']['routes']))));rows.append(row)
report=dict(conditions=len(rows),source_epochs=sum(x['n'] for x in rows),native_epoch_outputs=2*sum(x['n'] for x in rows),failures=failures,bad_status=status_bad,invalid_gradients=invalid,reference_comparisons=len(reference_rows),max_relative_reference_error=max((x['error']for x in reference_rows),default=0),above_requested=[x for x in reference_rows if x['error']>x['rtol']],rows=rows,reference_rows=reference_rows)
(P/'fixed-summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['rows','reference_rows']},indent=2))
