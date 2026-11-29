import ctypes as C,json,os,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0})
l=C.CDLL(str(P/sys.argv[1]));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
source=json.loads((P.parent/'triple_ld_local_precision/validation-final.json').read_text())['rows'];rows=[]
original=source
cases=[original[i]['case']for i in [30,32,40]]+[dict(lenses=[[0.,0.],[1.,0.],[-.4,.6]],masses=[.72,.2,.08],source=[.1,.15],rho=.15),dict(lenses=[[0.,0.],[1.,0.],[-.4,.6]],masses=[.72,.2,.08],source=[.1258549239677236,.06379371886791989],rho=.3)]
source=[dict(case=c,limb=u,rtol=tol)for c in cases for u in [.1,.9,1.]for tol in [1e-3,1e-4]]
for index,r in enumerate(source):
 c=r['case'];p=[*c['source'],c['rho'],*c['masses'][1:],c['lenses'][1][0],*c['lenses'][2]];h=l.create()
 def call(p,u,tol,mode):
  o=(C.c_double*24)();t=time.thread_time_ns();l.evaluate(h,(C.c_double*8)(*p),u,tol,mode,o);return dict(output=list(o),cpu_ms=(time.thread_time_ns()-t)/1e6)
 after=call(p,r['limb'],r['rtol'],2);strict=call(p,r['limb'],min(1e-6,r['rtol']),1)
 ratio=max(abs(a-b)/(1e-4+2e-4*abs(b))for a,b in zip(after['output'][12:20],strict['output'][12:20]))
 row=dict(index=index,case=c,limb=r['limb'],rtol=r['rtol'],after=after,strict=strict,ratio=ratio);rows.append(row)
 l.destroy(h);(P/sys.argv[2]).write_text(json.dumps(dict(rows=rows),indent=2))
 print(index,r['limb'],r['rtol'],'valid',after['output'][4],strict['output'][4], 'ratio',round(ratio,3), 'ms',round(after['cpu_ms'],2),round(strict['cpu_ms'],2),flush=True)
