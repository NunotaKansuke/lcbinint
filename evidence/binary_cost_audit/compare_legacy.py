import ctypes as C,json,os,time,statistics as S
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent.parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(D/'legacy.so'));l.evaluate.argtypes=[C.POINTER(C.c_double),C.POINTER(C.c_double),C.c_int,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];rows=[]
for i in [2,15,23,25]:
 case=json.loads((R/f'evidence/binary_triple_broad_cost/case-{i:03d}.json').read_text())['case'];p=case['p'];w=complex(p[0],p[1]);a=p[4];m0=1/(1+p[3]);m1=1-m0;z=np.polynomial.Polynomial([0j,1]);d=z*(z-a);n=w.conjugate()*d+m0*(z-a)+m1*z;poly=(z-w)*n*(n-a*d)-m0*d*(n-a*d)-m1*d*n;images=[r for r in poly.roots()if abs(r-m0/r.conjugate()-m1/(r.conjugate()-a)-w)<1e-7];assert len(images)in[3,5]
 seeds=(C.c_double*(2*len(images)))(*[v for r in images for v in[r.real,r.imag]]);params=(C.c_double*5)(*p)
 for u in [0.,.5]:
  samples={};outputs={}
  for mode in[0,1]:
   samples[mode]=[]
   for k in range(5):
    out=(C.c_double*16)();start=time.thread_time_ns();l.evaluate(params,seeds,len(images),u,1e-3,mode,out);dt=(time.thread_time_ns()-start)/1e6
    if k:samples[mode].append(dt)
    outputs[mode]=[v if np.isfinite(v)else None for v in out]
  r=dict(case=case,limb=u,rtol=1e-3,images=[[v.real,v.imag]for v in images],samples=samples,outputs=outputs,medians={k:S.median(v)for k,v in samples.items()});rows.append(r);(D/'legacy-results.json').write_text(json.dumps(rows,indent=2));print(i,u,r['medians'],{k:o[:6]for k,o in outputs.items()},flush=True)
