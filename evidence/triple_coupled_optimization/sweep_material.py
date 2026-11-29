import ctypes as C,json,os,time
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'patterson-material-tuning.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate_tuned.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_double)];l.evaluate_charted.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.support_workload.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_int,C.POINTER(C.c_double)]
for p in [[.1,.15,.15,.2,.08,1.,-.4,.6],[.1258549239677236,.06379371886791989,.3,.2,.08,1.,-.4,.6]]:
 for tol in [1e-3,1e-4]:
  for omit in [0,1]:
   h=l.create();o=(C.c_double*6)();l.support_workload(h,(C.c_double*8)(*p),tol,omit,o);l.destroy(h);print('SUPPORT',p[:3],tol,omit,list(o),flush=True)
data=json.loads((P/'patterson-hermite-broad.json').read_text())['rows'];rows=[]
for width,minimum,critical in [(0,3,8),(0,3,4),(1,3,8),(2,3,8),(3,3,8),(4,3,8),(6,3,8),(0,4,8)]:
 results=[];t=time.thread_time()
 for r in data:
  h=l.create();o=(C.c_double*24)()
  if width:l.evaluate_charted(h,(C.c_double*8)(*r['p']),r['limb'],r['rtol'],width,minimum,o)
  else:l.evaluate_tuned(h,(C.c_double*8)(*r['p']),r['limb'],r['rtol'],minimum,1,critical,o)
  l.destroy(h);ratio=max(abs(a-b)/(1e-4+2e-4*abs(b))for a,b in zip(o[12:20],r['reference'][12:20]));results.append(dict(base=r['base'],repeat=r['repeat'],limb=r['limb'],rtol=r['rtol'],ratio=ratio,output=list(o),passed=bool(o[2]and o[3]and o[4]and ratio<=1)))
 row=dict(width=width,minimum=minimum,critical=critical,cpu_seconds=time.thread_time()-t,rows=results);rows.append(row);print(width,minimum,critical,sum(r['passed']for r in results),'/',len(results),'seconds',row['cpu_seconds'],flush=True)
 for r in results:
  if not r['passed']:print('FAILED',r['base'],r['repeat'],r['limb'],r['rtol'],r['ratio'],flush=True)
(P/'material-chart-sweep.json').write_text(json.dumps(rows,indent=2))
