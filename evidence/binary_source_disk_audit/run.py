import ctypes as C,pathlib,json,os,time,statistics,math
import VBMicrolensing as V
P=pathlib.Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'kernel.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*7+[C.POINTER(C.c_double)];l.last_error.restype=C.c_char_p
cases=[('axis',2.,0.,.02,.1,1.),('tiny',.5,.4,.0001,.1,1.),('ordinary',.5,.4,.03,.1,1.),('equal',.5,.4,.03,1.,1.),('planet',.1,.2,.03,.001,1.2),('contact',.2,.1,.2,.1,1.)];rows=[]
for name,x,y,rho,q,s in cases:
 for limb in [0.,.5]:
  refs=[]
  for rel,acc in [(1e-7,1e-9),(1e-9,1e-11)]:
   b=V.VBMicrolensing();b.a1=limb;b.a2=0;b.SetLDprofile(b.LDlinear);b.Tol=acc;b.RelTol=rel
   mu=b.BinaryMagDark(s,q,x-q/(1+q)*s,y,rho,acc) if limb else b.BinaryMag(s,q,x-q/(1+q)*s,y,rho,acc)
   refs.append(dict(mu=mu,rtol=rel,atol=acc))
  for tol in [.001,.0001]:
   states={mode:l.create() for mode in range(4)};data={str(mode):[] for mode in range(4)};first={}
   for i in range(20):
    for mode in (range(4) if i%2 else range(3,-1,-1)):
     out=(C.c_double*20)();cpu=time.thread_time_ns();wall=time.perf_counter_ns();l.evaluate(states[mode],mode,x,y,rho,q,s,limb,tol,out);wall=(time.perf_counter_ns()-wall)/1e6;cpu=(time.thread_time_ns()-cpu)/1e6;err=l.last_error().decode();a=list(out)
     rec=dict(cpu_ms=cpu,wall_ms=wall,out=a,exception=err)
     if i==0:first[str(mode)]=rec
     if i>=4:data[str(mode)].append(rec)
   for state in states.values():l.destroy(state)
   median={mode:dict(cpu_ms=statistics.median(r['cpu_ms'] for r in v),wall_ms=statistics.median(r['wall_ms'] for r in v),seed_ms=statistics.median(r['out'][0]*1000 for r in v),kernel_ms=statistics.median(r['out'][1]*1000 for r in v),converged=all(r['out'][4] for r in v),finite_gradient=all(r['out'][8] for r in v),exceptions=list(dict.fromkeys(r['exception'] for r in v if r['exception'])),mu=v[-1]['out'][2],error=v[-1]['out'][3],nodes=v[-1]['out'][6]) for mode,v in data.items()}
   row=dict(case=name,primary_source=[x,y],rho=rho,q=q,s=s,limb=limb,rtol=tol,atol=0,reference_vbm=refs,first_call=first,samples=data,median=median)
   rows.append(row);P.joinpath('results.json').write_text(json.dumps(dict(rows=rows,protocol='Direct forced integrators; separate finite/point/prepared state per route, alternating order, 4 warmups +16 timings; each call includes clearance or seed/support preparation; CPU0 thread CPU and wall ms; first-call times are fresh objects but shared static tables/caches may already be initialized',modes={'0':'source disk normal production gate','1':'source disk repair gate (requires smooth disk, wider eligibility)','2':'fused algebraic gradient with source repair callback disabled','3':'algebraic value only'},vbm_module=V.__file__),indent=2))
   print(name,limb,tol,[(k,round(v['cpu_ms'],4),v['converged'],v['mu'],v['nodes'],v['exceptions']) for k,v in median.items()],'VBM',refs[-1]['mu'],flush=True)
