import ctypes as C,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent
ref=json.loads((P/'selected-new-geometry-fd.json').read_text())['rows']
l=C.CDLL(str(P/sys.argv[1]));l.create.restype=C.c_void_p;l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.destroy.argtypes=[C.c_void_p];rows=[]
for u in [0.,.5]:
 for tol in [1e-3,1e-4]:
  h=l.create();o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(.127,.064,.295,.18,.09,1.03,-.42,.61),u,tol,2,o);l.destroy(h)
  ratios=[(abs(o[12+r['parameter']]-r['reference'])+r['reference_uncertainty'])/r['budget']for r in ref if r['limb']==u and r['rtol']==tol];rows.append(dict(limb=u,rtol=tol,output=list(o),ratios=ratios));print(u,tol,max(ratios),o[5],o[6],flush=True)
(P/sys.argv[2]).write_text(json.dumps(rows,indent=2))
assert all(max(r['ratios'])<=1 and all(r['output'][i]for i in [2,3,4])for r in rows)
