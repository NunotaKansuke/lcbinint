import ctypes as C,pathlib,json,os,time
P=pathlib.Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'kernel.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*7+[C.POINTER(C.c_double)];l.last_error.restype=C.c_char_p
cases=[('axis',2.,0.,.02,.1,1.),('tiny',.5,.4,.0001,.1,1.),('ordinary',.5,.4,.03,.1,1.),('equal',.5,.4,.03,1.,1.),('planet',.1,.2,.03,.001,1.2),('contact',.2,.1,.2,.1,1.)];rows=[]
import VBMicrolensing as V
for name,x,y,rho,q,s in cases:
 row=dict(case=name,args=[x,y,rho,q,s],outputs={});u=.5
 for mode in range(4):
  state=l.create();out=(C.c_double*20)();t=time.thread_time();l.evaluate(state,mode,x,y,rho,q,s,u,.001,out);dt=time.thread_time()-t;err=l.last_error().decode();l.destroy(state);row['outputs'][str(mode)]=dict(out=list(out),cpu_ms=dt*1000,exception=err)
 b=V.VBMicrolensing();b.Tol=1e-9;b.RelTol=1e-7
 try:row['vbm']=b.BinaryMagDark(s,q,x-q/(1+q)*s,y,rho,u,1e-9)
 except Exception as e:row['vbm_error']=str(e)
 rows.append(row);P.joinpath('pilot.json').write_text(json.dumps(dict(rows=rows),indent=2));print(name,[(k,round(v['cpu_ms'],3),v['out'][2],v['out'][4:9],v['exception']) for k,v in row['outputs'].items()],row.get('vbm',row.get('vbm_error')),flush=True)
