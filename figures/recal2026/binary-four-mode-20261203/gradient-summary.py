import json
from pathlib import Path
from collections import Counter
import numpy as np
allrows=[]
for f in Path('.').glob('*-check.jsonl'):
 allrows.extend(dict(profile=f.stem.split('-')[0],**json.loads(l)) for l in f.open())
print('replay differs',sum((r['flag']=='1')!=r['replay'] for r in allrows))
for flag in ('0','1'):
 rows=[r for r in allrows if r['flag']==flag]
 for key in ['all',*sorted(set(r['reason'] for r in rows))]:
  rr=rows if key=='all' else [r for r in rows if r['reason']==key]
  stable=[r for r in rr if r['ok'] and r['drift']<=r['tol']/4]
  print(flag,key,len(rr),len(stable),sum(r['error']<=r['tol'] for r in stable),sum(r['error']>.01 for r in stable),max([r['error'] for r in stable],default=None))
 if flag=='0':
  for r in sorted((r for r in rows if r['ok'] and r['drift']<=r['tol']/4),key=lambda r:-r['error'])[:3]:print(r)
