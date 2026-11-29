import ctypes as C,json,os,time,statistics as S,sys
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0})
libs={k:C.CDLL(str(P/f))for k,f in [('old','before.so'),('new',sys.argv[1])]}
for l in libs.values():
 l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
fd=json.loads((P.parent/'triple_ld_local_precision/gradient-recheck/finite-difference.json').read_text())['rows']
rows=[];configs=[('value','new',0),('replay','new',2),('old_strict','old',1),('old_value_mesh','old',2)]
for name,x,y,rho in [('contact',.1,.15,.15),('large_contact',.1258549239677236,.06379371886791989,.3)]:
 for u in [0.,.5]:
  for tol in [.001,.0001]:
   refs=[next(r for r in fd if r['case']==name and r['limb']==u and r['parameter']==key)['finite_difference_step_sweep'][-1]['fd']for key in ['source_x','source_y','rho','m1','m2','lens1_x','lens2_x','lens2_y']]
   p=(C.c_double*8)(x,y,rho,.2,.08,1.,-.4,.6);states={k:libs[v].create()for k,v,m in configs};times={k:[]for k,_,_ in configs};out={}
   for i in range(15):
    order=configs[i%4:]+configs[:i%4]
    for k,v,mode in order:
     o=(C.c_double*24)();t=time.thread_time_ns();libs[v].evaluate(states[k],p,u,tol,mode,o);dt=(time.thread_time_ns()-t)/1e6
     assert o[2]and o[3]and (mode==0 or o[4]),(name,u,tol,k,list(o))
     if k in ['replay','old_strict']:
      assert all(abs(o[12+j]-ref)<=1e-4+2e-4*abs(ref)for j,ref in enumerate(refs)),(name,u,tol,k,list(o[12:20]),refs)
     if i>=3:times[k].append(dt)
     out[k]=list(o)
   for k,v,_ in configs:libs[v].destroy(states[k])
   med={k:S.median(t)for k,t in times.items()};row=dict(case=name,limb=u,rtol=tol,all_calls_converged=True,all_new_and_strict_gradient_calls_fd_checked=True,canonical_fd=refs,canonical_geometry=list(p),median_cpu_ms=med,raw_cpu_ms=times,output=out,added_percent=100*(med['replay']/med['value']-1),speedup_vs_old_strict=med['old_strict']/med['replay']);rows.append(row)
   print(name,u,tol,med,'added',row['added_percent'],flush=True)
   (P/sys.argv[2]).write_text(json.dumps(dict(cpu=0,timing='thread_time_ns; per-mode prepared state; 3 warm + 12 rotated samples; no build/IO; frequency not fixed',rows=rows),indent=2))
