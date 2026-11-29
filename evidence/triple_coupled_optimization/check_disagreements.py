import ctypes as C,json,sys,os
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P.parent/'triple_primal_tangent/transport-final.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
rows=json.loads((P/'patterson-broad.json').read_text())['rows'];out=[]
for row in rows:
 if row['pass_after']:continue
 p=row['p'];d=[abs(a-b)/(1e-4+2e-4*abs(b))for a,b in zip(row['after'][12:20],row['reference'][12:20])];j=max(range(8),key=lambda j:d[j]);sweep=[]
 for step in [1e-4,3e-5,1e-5,3e-6]:
  vals=[];errs=[]
  for sign in [-1,1]:
   q=list(p);q[j]+=step*sign;h=l.create();o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*q),row['limb'],1e-10,0,o);l.destroy(h);assert o[2]and o[3],list(o);vals.append(o[0]);errs.append(o[1])
  fd=(vals[1]-vals[0])/(2*step);sweep.append(dict(step=step,fd=fd,reported_uncertainty=sum(errs)/(2*step)));print(row['base'],row['repeat'],j,step,fd,'candidate',row['after'][12+j],'strict',row['reference'][12+j],flush=True)
 out.append(dict(p=p,limb=row['limb'],rtol=row['rtol'],component=j,candidate=row['after'][12+j],strict=row['reference'][12+j],sweep=sweep))
(P/'patterson-disagreements-fd.json').write_text(json.dumps(dict(rows=out),indent=2))
