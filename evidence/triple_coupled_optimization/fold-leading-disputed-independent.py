import ctypes as C,json,hashlib,os,signal,sys
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});signal.alarm(90)
file=P/(sys.argv[1]if len(sys.argv)>1 else 'scalar-stationary-scan-stream.so');lib=C.CDLL(str(file));lib.create.restype=C.c_void_p;lib.destroy.argtypes=[C.c_void_p];lib.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
p=[0.08, 0.18, 0.25, 0.2, 0.08, 1.0, -0.4, 0.6];raw=[];rows=[];cache={};target=P/(sys.argv[2] if len(sys.argv)>2 else 'fresh-independent-fd.json')
def save():target.write_text(json.dumps(dict(kernel_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),geometry=p,scalar_rtol=1e-10,reference='Independent scalar5-point differences with step-halving and propagated scalar error; gradients never control the mesh.',raw=raw,rows=rows),indent=2)+'\n')
def call(x,u,tol,mode):
 h=lib.create();o=(C.c_double*24)();lib.evaluate(h,(C.c_double*8)(*x),u,tol,mode,o);lib.destroy(h);return list(o)
for u in [0.,.5]:
 gradients={tol:call(p,u,tol,2)for tol in [1e-3,1e-4]}
 for j in range(8):
  sweep=[]
  for step in [1e-3,5e-4,2.5e-4]:
   values=[]
   for k in [-2,-1,1,2]:
    shift=k*step;key=(u,j,shift)
    if key not in cache:
     x=p.copy();x[j]+=shift;o=call(x,u,1e-10,0);cache[key]=o;raw.append(dict(limb=u,parameter=j,shift=shift,output=o));save();assert o[2]and o[3],raw[-1]
    values.append(cache[key])
   weights=[1,-8,8,-1];fd=sum(w*v[0]for w,v in zip(weights,values))/(12*step);error=sum(abs(w)*v[1]for w,v in zip(weights,values))/(12*step);sweep.append(dict(step=step,fd=fd,propagated_value_error=error))
  fd=sweep[-1]['fd'];uncertainty=abs(fd-sweep[-2]['fd'])+sweep[-1]['propagated_value_error']+sweep[-2]['propagated_value_error'];budget=1e-4+2e-4*abs(fd)
  for tol,out in gradients.items():
   g=out[12+j];rows.append(dict(limb=u,parameter=j,rtol=tol,gradient=g,reference=fd,sweep=sweep,reference_uncertainty=uncertainty,budget=budget,reference_resolved=uncertainty<budget*.5,passed=bool(out[2]and out[3]and out[4]and abs(g-fd)+uncertainty<=budget)));save()
  print(u,j,fd,uncertainty,[r['passed']for r in rows[-2:]],flush=True)
assert all(r['reference_resolved']and r['passed']for r in rows),[r for r in rows if not r['reference_resolved']or not r['passed']]
print('PASS',len(rows),'fresh independent canonical gradients; max budget ratio',max((abs(r['gradient']-r['reference'])+r['reference_uncertainty'])/r['budget']for r in rows),flush=True)
