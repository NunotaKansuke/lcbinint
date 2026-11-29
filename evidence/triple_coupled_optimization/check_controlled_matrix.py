import ctypes as C,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;l=C.CDLL(str(P/'controlled-kronrod.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate_controlled.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_double,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_double)]
data=json.loads((P/'patterson-hermite-broad.json').read_text())['rows'];out=[]
for angular in [.3,.1]:
 rows=[]
 for r in data:
  if r['limb']==0:continue
  h=l.create();o=(C.c_double*24)();l.evaluate_controlled(h,(C.c_double*8)(*r['p']),r['limb'],r['rtol'],2.,2,angular,8,o);l.destroy(h);ratio=max(abs(x-y)/(1e-4+2e-4*abs(y))for x,y in zip(o[12:20],r['reference'][12:20]));rows.append(dict(base=r['base'],repeat=r['repeat'],limb=r['limb'],rtol=r['rtol'],ratio=ratio,valid=bool(o[2]and o[3]and o[4]),output=list(o)))
 print(angular,sum(r['valid']and r['ratio']<=1 for r in rows),'/',len(rows),flush=True)
 for r in rows:
  if not r['valid'] or r['ratio']>1:print('FAIL',r['base'],r['repeat'],r['limb'],r['rtol'],r['ratio'],flush=True)
 out.append(dict(angular=angular,rows=rows))
(P/'controlled-ld-broad.json').write_text(json.dumps(out,indent=2)+'\n')
