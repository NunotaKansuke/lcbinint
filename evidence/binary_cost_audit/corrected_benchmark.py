import ctypes as C,json,time,os,statistics as S
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent.parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(D/'kernel.so'));l.binary_create.argtypes=[C.POINTER(C.c_double),C.c_int];l.binary_create.restype=C.c_void_p;l.binary_evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.binary_destroy.argtypes=[C.c_void_p];rows=[]
for c in json.loads((R/'evidence/binary_triple_broad_cost/inputs.json').read_text()):
 if c['kind']!='binary':continue
 p=(C.c_double*5)(*c['p'])
 for u in[0.,.5]:
  for tol in[1e-3,1e-4]:
   h=l.binary_create(p,1);samples={0:[],1:[]};outputs={}
   for j in range(13):
    for mode in([0,1]if j%2==0 else[1,0]):
     o=(C.c_double*16)();start=time.thread_time_ns();l.binary_evaluate(h,u,tol,mode,o);dt=(time.thread_time_ns()-start)/1e6
     if j>=3:samples[mode].append(dt)
     outputs[mode]=list(o)
   l.binary_destroy(h);med={k:S.median(v)for k,v in samples.items()};rows.append(dict(case=c,limb=u,rtol=tol,median_ms=med,ratio=med[1]/med[0],samples=samples,outputs=outputs))
   (D/'corrected-results.json').write_text(json.dumps(dict(protocol='Corrected default-router screen selects all128 binary conditions. Same physical disks; integrators receive COM source and barycentric=true. Exact support and seeds prepared outside both timed routes. CPU0 threadCPU;3warmups+10alternating samples; no concurrent compilation or validation. Not full API timing.',rows=rows),indent=2))
 print(c['id'],'done',flush=True)
