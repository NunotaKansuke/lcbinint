import ctypes as C,json,os,time
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'patterson-diagnostic.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate_tuned.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_double)]
data=json.loads((P/'patterson-broad.json').read_text())['rows'];fixture=next(r for r in data if r['base']==0 and r['repeat']==0 and r['limb']==.5 and r['rtol']==1e-3);rows=[]
for radial,angular,critical in [(3,1,8),(4,1,8),(5,1,8),(3,.1,8),(3,.01,8),(3,.001,8),(3,1,16),(3,1,32),(3,1,64),(4,.01,32),(5,.001,64)]:
 h=l.create();o=(C.c_double*24)();t=time.thread_time_ns();l.evaluate_tuned(h,(C.c_double*8)(*fixture['p']),.5,1e-3,radial,angular,critical,o);dt=(time.thread_time_ns()-t)/1e6;l.destroy(h);ref=fixture['reference'];ratio=max(abs(a-b)/(1e-4+2e-4*abs(b))for a,b in zip(o[12:20],ref[12:20]));rows.append(dict(radial_minimum=radial,angular_budget_scale=angular,critical_order=critical,cpu_ms=dt,output=list(o),ratio=ratio));print(radial,angular,critical,round(dt,3),'converged',bool(o[2]),'dx',o[12],'ratio',ratio,flush=True)
(P/'patterson-remainder-diagnosis.json').write_text(json.dumps(dict(fixture=fixture,rows=rows),indent=2))
