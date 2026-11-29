import ctypes as C,json,hashlib,os
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});library=P/'real-physical-stream.so';l=C.CDLL(str(library));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
r=json.loads((P/'endpoint-cofactor-adaptive-fresh.json').read_text())['rows'][0];p=r['canonical_geometry'];raw=[];rows=[];target=P/'wide-contact-independent-fd.json'
def save():target.write_text(json.dumps(dict(kernel_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),note='Independent scalar5-point finite differences. Fixed gradient budget1e-4+2e-4|reference|; scalar errors propagated and step-halving uncertainty retained. Failed scalar evaluations are not references.',geometry=p,parameter='lens2_y',raw=raw,rows=rows),indent=2)+'\n')
for tol in [1e-9,1e-10]:
 cache={};sweep=[]
 for step in [1e-3,5e-4,2.5e-4]:
  outputs=[]
  for k in [-2,-1,1,2]:
   shift=k*step
   if shift not in cache:
    v=p.copy();v[7]+=shift;h=l.create();o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*v),0.,tol,0,o);l.destroy(h);cache[shift]=list(o);raw.append(dict(rtol=tol,shift=shift,output=list(o)));save();assert o[2]and o[3],raw[-1]
   outputs.append(cache[shift])
  w=[1,-8,8,-1];fd=sum(a*b[0]for a,b in zip(w,outputs))/(12*step);error=sum(abs(a)*b[1]for a,b in zip(w,outputs))/(12*step);sweep.append(dict(step=step,fd=fd,propagated_error=error));print(tol,step,fd,error,flush=True)
 uncertainty=abs(sweep[-1]['fd']-sweep[-2]['fd'])+sweep[-1]['propagated_error']+sweep[-2]['propagated_error'];fd=sweep[-1]['fd'];budget=1e-4+2e-4*abs(fd);a=r['after']['output'][19];b=r['reference']['output'][19];rows.append(dict(scalar_rtol=tol,sweep=sweep,reference_uncertainty=uncertainty,budget=budget,reference_resolved=uncertainty<budget*.5,wide_gradient=a,old_comparator=b,wide_pass=abs(a-fd)+uncertainty<=budget,old_comparator_pass=abs(b-fd)+uncertainty<=budget));save()
 if uncertainty<budget*.5:break
print(rows[-1],flush=True)
