import ctypes as C,json,os,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent.parent/"triple_coupled_optimization";old=P.parent/'triple_gradient_shape_replay';os.sched_setaffinity(0,{0})
l=C.CDLL(str(P/sys.argv[1]));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
l.evaluate_controlled.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_double,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_double)]
def controlled(h,p,u,t,m,o):
 l.evaluate_controlled(h,p,u,t,float(os.environ.get('FEJER_WIDTH','1')),int(os.environ.get('FEJER_MIN','3')),float(os.environ.get('FEJER_ANGULAR','1')),6,o)
rows=[]
for name in ['holdout-release.json','holdout-extremes-release.json']:
 for r in json.loads((old/name).read_text())['rows']:
  c=r['case'];p=[*c['source'],c['rho'],*c['masses'][1:],c['lenses'][1][0],*c['lenses'][2]];h=l.create();o=(C.c_double*24)();t=time.thread_time_ns();controlled(h,(C.c_double*8)(*p),r['limb'],r['rtol'],2,o);dt=(time.thread_time_ns()-t)/1e6;l.destroy(h)
  ref=r['strict']['output'];ratio=max(abs(a-b)/(1e-4+2e-4*abs(b))for a,b in zip(o[12:20],ref[12:20]));valid=bool(o[2]and o[3]and o[4]and ratio<=1)
  row=dict(reference_file=name,index=r['index'],case=c,limb=r['limb'],rtol=r['rtol'],output=list(o),reference=ref,ratio=ratio,valid=valid,cpu_ms=dt);rows.append(row)
  print(name,r['index'],r['limb'],r['rtol'],valid,round(ratio,3),round(dt,3),flush=True)
(P/sys.argv[2]).write_text(json.dumps(dict(rows=rows),indent=2))
print('PASS',sum(r['valid']for r in rows),'/',len(rows),flush=True)
