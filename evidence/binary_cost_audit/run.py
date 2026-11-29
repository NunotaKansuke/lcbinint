import ctypes as C,json,time,os,statistics as S
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent.parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(D/'kernel.so'));l.binary_create.argtypes=[C.POINTER(C.c_double),C.c_int];l.binary_create.restype=C.c_void_p;l.binary_evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.binary_destroy.argtypes=[C.c_void_p];l.public_evaluate.argtypes=[C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
rows=[]
for i in [2,15,23,25,50]:
 if i==50:continue
 case=json.loads((R/f'evidence/binary_triple_broad_cost/case-{i:03d}.json').read_text())['case'];p=(C.c_double*5)(*case['p']);states={frame:l.binary_create(p,frame)for frame in [0,1]}
 for u in [0.,.5]:
  samples={};outputs={}
  for kind in ['primary','COM','public']:
   for mode in [0,1]:
    key=f'{kind}-{mode}';samples[key]=[]
    for k in range(5):
     o=(C.c_double*16)();start=time.thread_time_ns()
     if kind=='public':l.public_evaluate(p,u,1e-3,mode,o)
     else:l.binary_evaluate(states[int(kind=='COM')],u,1e-3,mode,o)
     dt=(time.thread_time_ns()-start)/1e6
     if k:samples[key].append(dt)
     outputs[key]=list(o)
  row=dict(case=case,limb=u,rtol=1e-3,medians={k:S.median(v)for k,v in samples.items()},samples=samples,outputs=outputs);rows.append(row);(D/'results.json').write_text(json.dumps(rows,indent=2));print(i,u,row['medians'],{k:(v[0],v[2],v[3],v[4])for k,v in outputs.items()},flush=True)
 for h in states.values():l.binary_destroy(h)
