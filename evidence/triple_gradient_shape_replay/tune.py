import ctypes as C,json,sys,time,os
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
l=C.CDLL(str(P/(sys.argv[1]if len(sys.argv)>1 else 'tunable.so')));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.replay_tuned.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.c_int,C.POINTER(C.c_double)]
fd=json.loads((R/'evidence/triple_ld_local_precision/gradient-recheck/finite-difference.json').read_text())['rows'];rows=[]
for name,x,y,rho in [('contact',.1,.15,.15),('large_contact',.1258549239677236,.06379371886791989,.3)]:
 for u in [0.,.5]:
  refs=[next(r for r in fd if r['case']==name and r['limb']==u and r['parameter']==n)['finite_difference_step_sweep'][-1]['fd']for n in ['source_x','source_y','rho','m1','m2','lens1_x','lens2_x','lens2_y']]
  for tol in [.001,.0001]:
   h=l.create();p=(C.c_double*8)(x,y,rho,.2,.08,1.,-.4,.6)
   for radial,angular in [(r,a)for r in [4,5,6,7]for a in ([4]if u==0 else [4,5,6,7])]:
    o=(C.c_double*24)();t=time.thread_time_ns();l.replay_tuned(h,p,u,tol,radial,angular,o);ms=(time.thread_time_ns()-t)/1e6
    errors=[abs(o[12+j]-ref)for j,ref in enumerate(refs)];ratio=max(e/(1e-4+2e-4*abs(ref))for e,ref in zip(errors,refs))
    row=dict(case=name,limb=u,rtol=tol,radial=radial,angular=angular,cpu_ms=ms,ratio=ratio,abs_error=max(errors),work=list(o[:6]),gradient=list(o[12:20]));rows.append(row)
    print(name,u,tol,radial,angular,round(ms,3),'ratio',round(ratio,3),flush=True)
    (P/(sys.argv[2]if len(sys.argv)>2 else 'tune.json')).write_text(json.dumps(dict(rows=rows),indent=2))
   l.destroy(h)
