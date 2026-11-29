import ctypes as C,json
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent.parent;l=C.CDLL(str(R/'evidence/binary_triple_broad_cost/binary-router.so'));l.screen.argtypes=[C.POINTER(C.c_double),C.c_double,C.c_double,C.POINTER(C.c_double)];rows=[]
for c in json.loads((R/'evidence/binary_triple_broad_cost/inputs.json').read_text()):
 if c['kind']!='binary':continue
 original=json.loads((R/f"evidence/binary_triple_broad_cost/case-{c['id']:03d}.json").read_text());p=c['p'].copy();p[0]-=p[3]/(1+p[3])*p[4]
 for u in [0.,.5]:
  for tol in [1e-3,1e-4]:
   out=(C.c_double*32)();l.screen((C.c_double*5)(*p),u,tol,out)
   old=next((r['method']for r in original['rows']+original['excluded']if r['limb']==u and r['rtol']==tol),None)
   rows.append(dict(case_id=c['id'],limb=u,rtol=tol,old_method=old,corrected_method=int(out[0]),point_mu=out[1]))
(D/'rescreen.json').write_text(json.dumps(dict(rows=rows),indent=2));print('old',sum(r['old_method']==7 for r in rows),'new',sum(r['corrected_method']==7 for r in rows),'changed',sum(r['old_method']!=r['corrected_method']for r in rows))
