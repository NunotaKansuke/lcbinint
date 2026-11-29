import json,math
from pathlib import Path
P=Path(__file__).resolve().parent;cases=json.loads((P/'cases.json').read_text());rows=[];failures=[]
for i,c in enumerate(cases):
 key=f'{i:04d}-{c["name"]}';engines={}
 for e in ['SinglePoly','MultiPoly','NoPoly']:
  f=P/'rows'/(key+'-'+e+'.json')
  if f.exists():engines[e]=json.loads(f.read_text())['mu']
  else:failures.append(dict(key=key,engine=e,error=json.loads(f.with_suffix('.failed.json').read_text())['error']))
 if len(engines)==3:
  for j,(sp,mp,np_) in enumerate(zip(engines['SinglePoly'],engines['MultiPoly'],engines['NoPoly'])):
   rows.append(dict(key=key,index=j,rtol=c['rtol'],SinglePoly=sp,MultiPoly=mp,NoPoly=np_,sp_disagreement=max(abs(sp/mp-1),abs(sp/np_-1)),mp_np_disagreement=abs(mp/np_-1)))
report=dict(points=len(rows),failures=failures,singlepoly_disagreements=[r for r in rows if r['sp_disagreement']>r['rtol']],max_mp_np_disagreement=max(r['mp_np_disagreement']for r in rows),worst_singlepoly=max(rows,key=lambda r:r['sp_disagreement']))
(P/'vbm-summary.json').write_text(json.dumps(report,indent=2));print('points',len(rows),'SP disagreements',len(report['singlepoly_disagreements']),'failures',len(failures),'MP/NP max difference',report['max_mp_np_disagreement']);print(report['worst_singlepoly'])
