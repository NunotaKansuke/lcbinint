import ctypes as C,json,os,time,statistics as S,hashlib
import numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});lib=P/'binary-kernel.so';l=C.CDLL(str(lib));l.binary_create.argtypes=[C.POINTER(C.c_double)];l.binary_create.restype=C.c_void_p;l.binary_destroy.argtypes=[C.c_void_p];l.binary_evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
m0=.8;m1=.2;a=1.;beta=.7;z=np.poly1d([1,0]);poly=m0*(z-a)**2+m1*z**2-complex(np.exp(1j*beta))*z**2*(z-a)**2;roots=np.roots(poly);critical=next(v for v in roots if v.imag>0 and v.real>0);source=lambda v:v-m0/v.conjugate()-m1/(v.conjugate()-a)
def near(b):
 poly=m0*(z-a)**2+m1*z**2-complex(np.exp(1j*b))*z**2*(z-a)**2;return min(np.roots(poly),key=lambda v:abs(v-critical))
c=source(critical);direction=(source(near(beta+1e-5))-source(near(beta-1e-5)))/(2e-5);normal=1j*direction/abs(direction);rows=[]
for rho in [.15,.3]:
 center=c+.98*rho*normal;p=[center.real,center.imag,rho,.25,1.];h=l.binary_create((C.c_double*5)(*p));assert h,p
 for limb in [0.,.5]:
  for tol in [1e-3,1e-4]:
   times={0:[],1:[]};outputs={}
   for k in range(28):
    for mode in ([0,1]if k%2==0 else[1,0]):
     out=(C.c_double*16)();t=time.thread_time_ns();l.binary_evaluate(h,limb,tol,mode,out);dt=(time.thread_time_ns()-t)/1e6;outputs[mode]=list(out)
     assert out[2]and out[9]and(mode==0 or out[5]),(p,limb,tol,mode,list(out))
     if k>=4:times[mode].append(dt)
   med={mode:S.median(values)for mode,values in times.items()};row=dict(p=p,limb=limb,rtol=tol,median_cpu_ms=med,raw_cpu_ms=times,output=outputs,added_percent=100*(med[1]/med[0]-1));rows.append(row);print(rho,limb,tol,med,'added',row['added_percent'],'nodes',outputs[0][4],outputs[1][4],flush=True)
 l.binary_destroy(h)
(P/'binary-contact-benchmark.json').write_text(json.dumps(dict(note='Integration-only diagnostic: identical external exact prepared support and complete physical seeds for both modes, preparation excluded; raw frontier coverage flags retained separately, external plan completion required, CPU0 thread CPU time, four warmups and24 alternating-order samples; gradients finite but not independently precision-certified in this diagnostic.',critical_image=[critical.real,critical.imag],caustic=[c.real,c.imag],kernel_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),rows=rows),indent=2))
