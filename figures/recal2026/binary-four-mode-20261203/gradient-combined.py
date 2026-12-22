from pathlib import Path
import json
from collections import Counter
rows=[]
for p in ('uniform','linear'):
 get=lambda name:[json.loads(x) for x in Path(f'{p}-{name}.jsonl').open()]
 second={(r['id'],r['tol']):r for r in get('second')}
 for r in get('check'):
  if r['flag']!='0':continue
  sr=second.get((r['id'],r['tol']))
  stable=lambda x:x['ok'] and x['drift']<=x['tol']/4
  if sr and stable(sr):r=sr
  rows.append((stable(r),r))
for name in ('all','angular_caustic_gradient_unverified','angular_gradient_accuracy_limited'):
 rr=[r for ok,r in rows if ok and (name=='all' or r['reason']==name)]
 print(name,len(rr),sum(r['error']<=r['tol'] for r in rr),max(r['error'] for r in rr))
 print(sorted(rr,key=lambda r:-r['error'])[:1])
print('unresolved',Counter(r['ok'] for ok,r in rows if not ok))
