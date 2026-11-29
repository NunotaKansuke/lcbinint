import ctypes as C,json,os,time,statistics as S
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'patterson-frames.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate_permuted.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.c_int,C.POINTER(C.c_double)];rows=[]
fixtures=json.loads((P/'patterson-unit-chart-benchmark.json').read_text())['rows']
for fixture in fixtures:
 p=fixture['canonical_geometry'];u=fixture['limb'];tol=fixture['rtol'];ref=fixture['canonical_fd'];handles={(m,i):l.create()for m in [0,2]for i in range(3)};times={k:[]for k in handles};outputs={};valid={}
 keys=list(handles)
 for repeat in range(16):
  ordering=keys[repeat%6:]+keys[:repeat%6]
  if repeat%2:ordering=ordering[::-1]
  for mode,primary in ordering:
   o=(C.c_double*24)();t=time.thread_time_ns();l.evaluate_permuted(handles[mode,primary],(C.c_double*8)(*p),u,tol,mode,primary,o);dt=(time.thread_time_ns()-t)/1e6
   if repeat>=4:times[mode,primary].append(dt)
   outputs[mode,primary]=list(o);valid[mode,primary]=bool(o[2]and o[3]and(mode==0 or o[4]and all(abs(o[12+j]-r)<=1e-4+2e-4*abs(r)for j,r in enumerate(ref))))
 for h in handles.values():l.destroy(h)
 row=dict(case=fixture['case'],limb=u,rtol=tol,p=p,routes=[dict(mode=k[0],primary=k[1],valid=valid[k],median_cpu_ms=S.median(v),raw_cpu_ms=v,output=outputs[k])for k,v in times.items()]);rows.append(row);print(row['case'],u,tol,[(r['mode'],r['primary'],r['valid'],round(r['median_cpu_ms'],3))for r in row['routes']],flush=True)
(P/'patterson-frame-comparison.json').write_text(json.dumps(dict(note='Diagnostic frame comparison, shared module, CPU 0, 4 warmup +12 rotated/reversed samples, frequency uncontrolled. Gradients checked against independent saved FD.',rows=rows),indent=2))
