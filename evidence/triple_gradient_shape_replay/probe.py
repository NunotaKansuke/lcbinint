import ctypes as C,json,os,time,statistics as S,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
libs={k:C.CDLL(str(P/f))for k,f in [('before','before.so'),('after',sys.argv[1]if len(sys.argv)>1 else 'replay.so')]}
for l in libs.values():
 l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
fd=json.loads((R/'evidence/triple_ld_local_precision/gradient-recheck/finite-difference.json').read_text())['rows']
rows=[]
for name,x,y,rho in [('contact',.1,.15,.15),('large_contact',.1258549239677236,.06379371886791989,.3)]:
 for u in [0.,.5]:
  for tol in [.001,.0001]:
   times={k:[]for k in ['before','after','value']};out={};states={k:libs['before'if k=='before'else'after'].create()for k in times}
   p=(C.c_double*8)(x,y,rho,.2,.08,1.,-.4,.6)
   for i in range(12):
    order=list(times);order=order[i%3:]+order[:i%3]
    for k in order:
     o=(C.c_double*24)();t=time.thread_time_ns();libs['before'if k=='before'else'after'].evaluate(states[k],p,u,tol,0 if k=='value'else 2,o);dt=(time.thread_time_ns()-t)/1e6
     if i>=3:times[k].append(dt)
     out[k]=list(o)
   for k,s in states.items():libs['before'if k=='before'else'after'].destroy(s)
   errors=[]
   for j,pname in enumerate(['source_x','source_y','rho','m1','m2','lens1_x','lens2_x','lens2_y']):
    ref=next(r for r in fd if r['case']==name and r['limb']==u and r['parameter']==pname)['finite_difference_step_sweep'][-1]['fd']
    errors.append(dict(parameter=pname,reference=ref,before=out['before'][12+j],after=out['after'][12+j],abs_error=abs(out['after'][12+j]-ref)))
   med={k:S.median(v)for k,v in times.items()};row=dict(case=name,limb=u,rtol=tol,median_ms=med,outputs=out,errors=errors);rows.append(row)
   (P/(sys.argv[2]if len(sys.argv)>2 else 'probe.json')).write_text(json.dumps(dict(rows=rows),indent=2))
   print(name,u,tol,med,'valid',out['after'][4],'abs',max(e['abs_error']for e in errors),'rel',max(e['abs_error']/max(.01,abs(e['reference']))for e in errors),flush=True)
