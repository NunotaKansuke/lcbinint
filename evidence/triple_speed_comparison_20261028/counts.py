import ctypes as C,json
from pathlib import Path
P=Path(__file__).resolve().parent; R=P.parent.parent
a=C.CDLL(str(R/'evidence/triple_coupled_optimization/final-verified.so'));a.create.restype=C.c_void_p;a.destroy.argtypes=[C.c_void_p];a.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
d=json.loads((P/'results.json').read_text());rows=[]
for r in d['rows']:
 p=(C.c_double*8)(*r['source'],r['rho'],.2,.08,1,-.4,.6);out={}
 for key,mode in [('value',0),('gradient',2)]:
  h=a.create()
  for i in range(5):
   o=(C.c_double*24)();a.evaluate(h,p,r['limb'],r['rtol'],mode,o)
  a.destroy(h);out[key]={k:o[j]for k,j in [('magnification',0),('error',1),('converged',2),('support',3),('value_evaluations',5),('derivative_evaluations',6),('quad_samples',7),('refinements',8),('global_radii',9),('continued_radii',10),('h_splits',22),('moving_panels',23)]}
 rows.append(dict(source=r['source'],rho=r['rho'],limb=r['limb'],rtol=r['rtol'],counts=out,gradient_faster=r['summary']['gradient']['median_ms']<r['summary']['value']['median_ms']))
(P/'counts.json').write_text(json.dumps(rows,indent=2))
for r in rows:
 if r['gradient_faster']:print(r)
