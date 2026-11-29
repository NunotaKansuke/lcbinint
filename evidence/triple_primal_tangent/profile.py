import ctypes as C,json,os,sys,statistics as S
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/sys.argv[1]));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.replay_profile.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.POINTER(C.c_double)];rows=[]
for name,x,y,rho in [('contact',.1,.15,.15),('large_contact',.1258549239677236,.06379371886791989,.3)]:
 for u in [0.,.5]:
  for tol in [.001,.0001]:
   h=l.create();p=(C.c_double*8)(x,y,rho,.2,.08,1.,-.4,.6);samples=[]
   for i in range(9):
    o=(C.c_double*26)();l.replay_profile(h,p,u,tol,o);assert o[2]and o[3]
    if i>=2:samples.append(list(o))
   l.destroy(h);r=dict(case=name,limb=u,rtol=tol,replay_wall_ms=S.median(o[8]for o in samples),search_wall_ms=S.median(o[24]for o in samples),search_calls=samples[0][25],raw=samples);rows.append(r);print(name,u,tol,'replay',round(r['replay_wall_ms'],3),'search',round(r['search_wall_ms'],3),'calls',r['search_calls'],flush=True)
(P/sys.argv[2]).write_text(json.dumps(dict(rows=rows,timing='same call scoped steady_clock; profiling adds two clock reads per search'),indent=2))
