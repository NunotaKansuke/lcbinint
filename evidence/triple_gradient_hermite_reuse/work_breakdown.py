import ctypes as C,json,os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/sys.argv[1]));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.replay_tuned.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.c_int,C.POINTER(C.c_double)];rows=[]
for name,x,y,rho in [('contact',.1,.15,.15),('large_contact',.1258549239677236,.06379371886791989,.3)]:
 for u in [0.,.5]:
  for tol in [.001,.0001]:
   h=l.create();o=(C.c_double*24)();p=(C.c_double*8)(x,y,rho,.2,.08,1.,-.4,.6)
   for i in range(3):l.replay_tuned(h,p,u,tol,6,4,o)
   l.destroy(h);assert o[2]and o[3];r=dict(case=name,limb=u,rtol=tol,canonical_geometry=list(p),reused_panels=o[9],reused_radii=o[10],geometry_checks=o[11],parameter_jets=o[4],quad_samples=o[5],output=list(o));rows.append(r);print(r['case'],u,tol,'reused',r['reused_panels'],r['reused_radii'],'checks',r['geometry_checks'],flush=True)
(P/sys.argv[2]).write_text(json.dumps(dict(stage_clocks='steady_clock wall times in output slots 6/7/8; not CPU attribution',rows=rows),indent=2))
