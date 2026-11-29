import ctypes as C,json,os,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0})
dl=C.CDLL('libdl.so.2');dl.dlmopen.argtypes=[C.c_long,C.c_char_p,C.c_int];dl.dlmopen.restype=C.c_void_p;dl.dlerror.restype=C.c_char_p
libs={}
for k,f in [('before',P.parent/'triple_gradient_retained_nodes/carried-anchor.so'),('after',P/sys.argv[1])]:
 h=dl.dlmopen(-1,os.fsencode(f),os.RTLD_NOW|os.RTLD_LOCAL)
 if not h:raise RuntimeError(dl.dlerror())
 l=C.CDLL(str(f),handle=h);l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];libs[k]=l
fixtures=[(.103,.148,.155,.2,.08,1.,-.4,.6),(.122,.067,.29,.2,.08,1.,-.4,.6),(.116,.172,.122,.2,.08,1.,-.4,.6),(.078,.182,.245,.2,.08,1.,-.4,.6),(.123,.078,.255,.08,.02,1.25,-.6,.4),(.097,.152,.102,.3,.3,1.,-.2,.9)]
rows=[]
def call(which,p,u,tol,mode):
 l=libs[which];h=l.create();o=(C.c_double*24)();t=time.thread_time_ns();l.evaluate(h,(C.c_double*8)(*p),u,tol,mode,o);l.destroy(h);return dict(output=list(o),cpu_ms=(time.thread_time_ns()-t)/1e6)
for index,p in enumerate(fixtures):
 for u in [0.,.5]:
  ref=call('before',p,u,1e-6,1)
  for tol in [1e-3,1e-4]:
   a=call('after',p,u,tol,2);b=call('before',p,u,tol,2)
   def ratio(r):return max(abs(x-y)/(1e-4+2e-4*abs(y))for x,y in zip(r['output'][12:20],ref['output'][12:20]))
   valid=all(r['output'][2]and r['output'][3]and r['output'][4]for r in [a,b,ref]);ra,rb=ratio(a),ratio(b)
   value_ratio=abs(a['output'][0]-ref['output'][0])/(tol*abs(ref['output'][0])+ref['output'][1]);valid=bool(valid and ra<=1 and value_ratio<=1)
   row=dict(index=index,canonical_geometry=p,limb=u,rtol=tol,reference=ref,before=b,after=a,gradient_budget_ratio=ra,before_gradient_budget_ratio=rb,value_budget_ratio=value_ratio,valid=valid);rows.append(row);(P/sys.argv[2]).write_text(json.dumps(dict(rows=rows),indent=2));print(index,u,tol,valid,'gradient',round(ra,4),'before',round(rb,4),'value',round(value_ratio,4),flush=True)
assert all(r['valid']for r in rows)
print('PASS',len(rows),'new holdout conditions',flush=True)
