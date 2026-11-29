import ctypes as C,os,time,json,statistics as S
from pathlib import Path
E=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});libs={}
for key in ['cached','direct']:
 l=C.CDLL(str(E/f'coefficient-cost-{key}.so'));l.coefficient_workload.argtypes=[C.POINTER(C.c_double),C.c_int,C.c_int];l.coefficient_workload.restype=C.c_double;libs[key]=l
p=(C.c_double*8)(.1,.15,.15,.2,.08,1.,-.4,.6);rows=[]
for n in [0,1,2,4,8,16,32,64,128]:
 samples={k:[]for k in libs};sums={}
 for repetition in range(14):
  for key in (['cached','direct']if repetition%2 else ['direct','cached']):
   start=time.thread_time_ns();value=libs[key].coefficient_workload(p,n,200);duration=(time.thread_time_ns()-start)/1e3/200
   if repetition>=4:samples[key].append(duration)
   sums[key]=value
 row=dict(tangent_queries=n,median_us={k:S.median(v)for k,v in samples.items()},raw_us=samples,sums=sums);rows.append(row);print(n,row['median_us'],flush=True)
(E/'coefficient-cost.json').write_text(json.dumps(dict(note='CPU0 paired thread CPU, 200 integral-cache constructions per sample; kernel cost diagnostic, not whole integration speed',rows=rows),indent=2))
