import ctypes as C,json,os,time
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'first-order-profile.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate_tuned.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_double)]
data=json.loads((P/'patterson-hermite-broad.json').read_text())['rows'];rows=[]
for scale in [1,10,40,80]:
 results=[];t=time.thread_time()
 for r in data:
  h=l.create();o=(C.c_double*24)();l.evaluate_tuned(h,(C.c_double*8)(*r['p']),r['limb'],r['rtol'],3,scale,8,o);l.destroy(h);ratio=max(abs(a-b)/(1e-4+2e-4*abs(b))for a,b in zip(o[12:20],r['reference'][12:20]));results.append(dict(base=r['base'],repeat=r['repeat'],limb=r['limb'],rtol=r['rtol'],ratio=ratio,output=list(o),passed=bool(o[2]and o[3]and o[4]and ratio<=1)))
 row=dict(scale=scale,cpu_seconds=time.thread_time()-t,rows=results);rows.append(row);print(scale,sum(r['passed']for r in results),'/',len(results),'seconds',row['cpu_seconds'],flush=True)
 for r in results:
  if not r['passed']:print('FAILED',r['base'],r['repeat'],r['limb'],r['rtol'],r['ratio'],flush=True)
(P/'first-order-angular-budget-sweep.json').write_text(json.dumps(rows,indent=2))
