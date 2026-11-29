import ctypes as C,json,os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(Path(sys.argv[1]).resolve()));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];rows=[]
for name,x,y,rho in [('contact',.1,.15,.15),('large_contact',.1258549239677236,.06379371886791989,.3)]:
 for u in [0.,.5]:
  for tol in [.001,.0001]:
   h=l.create();o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(x,y,rho,.2,.08,1,-.4,.6),u,tol,2,o);l.destroy(h);rows.append(dict(case=name,limb=u,rtol=tol,output=list(o)))
Path(sys.argv[2]).write_text(json.dumps(dict(rows=rows),indent=2))
