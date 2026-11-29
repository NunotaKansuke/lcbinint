import ctypes as C,json,os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'release.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];rows=[]
p=[.123,.078,.255,.08,.02,1.25,-.6,.4]
def call(p,u,tol,mode):
 h=l.create();o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*p),u,tol,mode,o);l.destroy(h);return list(o)
for u in [0.,.5]:
 a=call(p,u,1e-4,2);assert a[2]and a[3]and a[4]
 for k in [0,2,4]:
  r=dict(canonical_geometry=p,limb=u,parameter=k,gradient_output=a,analytic=a[12+k],steps=[]);rows.append(r)
  for h in [1e-4,3e-5]:
   plus=list(p);minus=list(p);plus[k]+=h;minus[k]-=h
   vp=call(plus,u,1e-8,0);vm=call(minus,u,1e-8,0);fd=(vp[0]-vm[0])/(2*h);budget=1e-4+2e-4*abs(fd)
   s=dict(h=h,pair=[dict(geometry=plus,output=vp),dict(geometry=minus,output=vm)],finite_difference=fd,budget=budget,error=abs(fd-r['analytic']),converged=bool(vp[2]and vp[3]and vm[2]and vm[3]));r['steps'].append(s)
   (P/'fresh-fd.json').write_text(json.dumps(dict(value_rtol=1e-8,gradient_rtol=1e-4,atol=0,rows=rows),indent=2))
   print(u,k,h,s['converged'],s['error']/budget,flush=True)
   assert s['converged']and s['error']<=budget
print('PASS',len(rows),'components,',sum(len(r['steps'])for r in rows),'new step pairs',flush=True)
