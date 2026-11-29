import ctypes as C,json,os,time,statistics as S,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});f=D/'binary-current.so';l=C.CDLL(str(f));l.binary_create.argtypes=[C.POINTER(C.c_double)];l.binary_create.restype=C.c_void_p;l.binary_destroy.argtypes=[C.c_void_p];l.binary_evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
rows=[]
for ref in json.loads((D/'binary-current-work.json').read_text())['rows']:
 h=l.binary_create((C.c_double*5)(*ref['p']));assert h;samples={0:[],1:[]};outputs={}
 for i in range(20):
  for mode in ([0,1]if i%2==0 else[1,0]):
   o=(C.c_double*16)();t=time.thread_time_ns();l.binary_evaluate(h,ref['limb'],ref['rtol'],mode,o);dt=(time.thread_time_ns()-t)/1e6
   assert o[2]and o[9]and(mode==0 or o[5]);outputs[mode]=list(o)
   if i>=4:samples[mode].append(dt)
 l.binary_destroy(h);m={mode:S.median(v)for mode,v in samples.items()};row=dict(p=ref['p'],limb=ref['limb'],rtol=ref['rtol'],median_ms=m,ratio=m[1]/m[0],raw_ms=samples,outputs=outputs);rows.append(row)
 print(ref['p'][2],ref['limb'],ref['rtol'],m,'ratio',row['ratio'],flush=True)
 (D/'binary-current-timing.json').write_text(json.dumps(dict(protocol='Current binary static libraries. Same exact external support and physical seeds; preparation excluded. Direct point integrators; CPU0 thread CPU time, four warmups+sixteen alternating-order samples. Not a triple versus binary absolute-time comparison. Finite gradients are not an independent accuracy certificate.',sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=rows),indent=2))
