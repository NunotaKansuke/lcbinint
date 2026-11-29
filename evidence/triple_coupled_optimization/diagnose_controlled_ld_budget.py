import ctypes as C,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;l=C.CDLL(str(P/'controlled-kronrod.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate_controlled.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_double,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_double)]
data=json.loads((P.parent/'triple_primal_tangent/broad-gate025.json').read_text())['rows'];rows=[]
for r in data:
 if not(r['base']==1 and r['repeat']==0 and r['limb']>0 and r['rtol']==.001):continue
 for radial in [2,3]:
  for angular in [.3,.1,.03,.01]:
   for critical in [8]:
    h=l.create();o=(C.c_double*24)();l.evaluate_controlled(h,(C.c_double*8)(*r['p']),r['limb'],r['rtol'],2.,radial,angular,critical,o);l.destroy(h)
    ratio=max(abs(x-y)/(1e-4+2e-4*abs(y))for x,y in zip(o[12:20],r['reference'][12:20]));row=dict(limb=r['limb'],radial=radial,angular=angular,critical=critical,ratio=ratio,valid=bool(o[2]and o[3]and o[4]),output=list(o));rows.append(row);print(r['limb'],radial,angular,critical,ratio,bool(o[2]),flush=True)
(P/'controlled-ld-budget-sweep.json').write_text(json.dumps(rows,indent=2)+'\n')
