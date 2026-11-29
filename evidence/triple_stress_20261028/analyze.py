import json,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
rows=[];suspects=[]
for inp in sorted((P/'inputs').glob('*.json')):
 c=json.loads(inp.read_text()); engines={}
 for e in ['value','gradient','SinglePoly','MultiPoly','NoPoly']:
  f=P/'rows'/(inp.stem+'-'+e+'.json')
  if f.exists():engines[e]=json.loads(f.read_text())
 if len(engines)<5:continue
 ref=np.array([engines[e]['mu'] for e in ['SinglePoly','MultiPoly','NoPoly']]);med=np.median(ref,axis=0)
 errs={e:np.abs(np.array(d['mu'])/med-1) for e,d in engines.items()}
 spread=np.max(np.abs(ref/med-1),axis=0)
 bad=np.where((errs['value']>c['rtol'])|(errs['gradient']>c['rtol'])|(spread>c['rtol'])|(np.array(engines['value']['status'])!=0)|(np.array(engines['gradient']['status'])!=0)|(~np.array(engines['gradient']['gradient_valid'])))[0]
 row=dict(key=inp.stem,n=len(med),max_errors={e:float(x.max()) for e,x in errs.items()},max_reference_spread=float(spread.max()),bad_epochs=bad.tolist(),routes=engines['value']['routes'])
 rows.append(row)
 for j in bad:
  suspects.append(dict(key=inp.stem,index=int(j),condition=dict(c,epochs=[c['epochs'][j]]),values={e:d['mu'][j] for e,d in engines.items()},status={e:engines[e]['status'][j] for e in ['value','gradient']},reference_spread=float(spread[j])))
report=dict(complete_conditions=len(rows),epochs=sum(x['n'] for x in rows),suspects=suspects,rows=rows)
(P/'analysis.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(complete_conditions=len(rows),epochs=report['epochs'],suspect_count=len(suspects),suspects=suspects[:12]),indent=2))
