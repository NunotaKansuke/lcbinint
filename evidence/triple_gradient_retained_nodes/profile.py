import ctypes as C,json,os,time
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'profile.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.profile_read.argtypes=[C.POINTER(C.c_double)];rows=[]
for x,y,rho in [(.1,.15,.15),(.1258549239677236,.06379371886791989,.3)]:
 for u in [0,.5]:
  h=l.create();p=(C.c_double*8)(x,y,rho,.2,.08,1,-.4,.6);o=(C.c_double*24)();l.evaluate(h,p,u,.001,2,o);l.profile_reset();t=time.thread_time_ns()
  for i in range(10):l.evaluate(h,p,u,.001,2,o)
  total=(time.thread_time_ns()-t)/1e7;a=(C.c_double*6)();l.profile_read(a);l.destroy(h);r=dict(geometry=list(p),limb=u,total_ms=total,stage_ms=[v/10 for v in a[:3]],calls=[v/10 for v in a[3:]]);rows.append(r);print(r,flush=True)
(P/'profile.json').write_text(json.dumps(dict(stages=['endpoint','angular_chart','radial_complex_pair'],rows=rows),indent=2))
