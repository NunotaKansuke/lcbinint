import ctypes as C,json,os,time,statistics as S,sys,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;old=P.parent/'triple_gradient_shape_replay';os.sched_setaffinity(0,{0})
files={'before':P/(sys.argv[3] if len(sys.argv)>3 else 'shared-angular-stream.so'),'after':P/sys.argv[1]}
# Separate ELF namespaces prevent GNU-unique inline static quadrature caches
# from aliasing between differently compiled header versions.
dl=C.CDLL('libdl.so.2');dl.dlmopen.argtypes=[C.c_long,C.c_char_p,C.c_int];dl.dlmopen.restype=C.c_void_p;dl.dlerror.restype=C.c_char_p
libs={}
for k,v in files.items():
 handle=dl.dlmopen(-1,os.fsencode(v),os.RTLD_NOW|os.RTLD_LOCAL)
 if not handle:raise RuntimeError(dl.dlerror())
 libs[k]=C.CDLL(str(v),handle=handle)

for l in libs.values():
 l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
fd=json.loads((P.parent/'triple_ld_local_precision/gradient-recheck/finite-difference.json').read_text())['rows'];rows=[]
configs=[('before_value','before',0),('after_gradient','after',2),('after_value','after',0),('before_gradient','before',2)]
for name,x,y,rho in [('contact',.1,.15,.15),('large_contact',.1258549239677236,.06379371886791989,.3)]:
 for u in [0.,.5]:
  for tol in [.001,.0001]:
   refs=[next(r for r in fd if r['case']==name and r['limb']==u and r['parameter']==key)['finite_difference_step_sweep'][-1]['fd']for key in ['source_x','source_y','rho','m1','m2','lens1_x','lens2_x','lens2_y']]
   p=(C.c_double*8)(x,y,rho,.2,.08,1.,-.4,.6);states={k:libs[v].create()for k,v,m in configs};times={k:[]for k,_,_ in configs};outputs={};stages={k:[]for k,_,_ in configs}
   for i in range(28):
    order=configs[i%4:]+configs[:i%4]
    if i%8>=4:order=order[::-1]
    for k,v,mode in order:
     o=(C.c_double*24)();t=time.thread_time_ns();libs[v].evaluate(states[k],p,u,tol,mode,o);dt=(time.thread_time_ns()-t)/1e6
     assert o[2]and o[3]and(mode==0 or o[4]),(name,u,tol,k,list(o))
     if mode:assert all(abs(o[12+j]-ref)<=1e-4+2e-4*abs(ref)for j,ref in enumerate(refs)),(name,u,tol,k,list(o[12:20]),refs)
     if i>=4:times[k].append(dt);stages[k].append(list(o[20:22]))
     outputs[k]=list(o)
   for k,v,_ in configs:libs[v].destroy(states[k])
   med={k:S.median(t)for k,t in times.items()};r=dict(case=name,limb=u,rtol=tol,canonical_geometry=list(p),median_cpu_ms=med,raw_cpu_ms=times,output=outputs,stages=stages,canonical_fd=refs,gradient_speedup=med['before_gradient']/med['after_gradient'],added_percent=100*(med['after_gradient']/med['after_value']-1));rows.append(r)
   print(name,u,tol,{k:round(v,3)for k,v in med.items()},'speedup',round(r['gradient_speedup'],3),'added',round(r['added_percent'],1),flush=True)
   (P/sys.argv[2]).write_text(json.dumps(dict(cpu=0,timing='thread_time_ns, prepared per route, 4 warm + 24 rotated/reversed samples, frequency uncontrolled; dlmopen isolated namespaces',libraries={k:dict(path=str(v),sha256=hashlib.sha256(v.read_bytes()).hexdigest())for k,v in files.items()},rows=rows),indent=2))
