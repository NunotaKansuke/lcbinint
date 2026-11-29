import ctypes as C,json,os,time
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'binary-precise-kernel.so'));l.binary_create.argtypes=[C.POINTER(C.c_double)];l.binary_create.restype=C.c_void_p;l.binary_destroy.argtypes=[C.c_void_p];l.binary_evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
base=json.loads((P/'binary-contact-benchmark.json').read_text())['rows'];p=base[0]['p'];cache={};raw=[];rows=[];target=P/'binary-contact-fd4.json'
def save():target.write_text(json.dumps(dict(note='Independent scalar5-point derivative, step-halving; returned error is propagated. Existing binary precision flags do not certify derivatives. Stop on failed scalar reference.',raw=raw,rows=rows),indent=2)+'\n')
def value(j,shift,limb):
 key=j,shift,limb
 if key not in cache:
  x=p.copy();x[j]+=shift;h=l.binary_create((C.c_double*5)(*x));assert h;o=(C.c_double*16)();l.binary_evaluate(h,limb,1e-8,2,o);l.binary_destroy(h);cache[key]=list(o);raw.append(dict(p=x,parameter=j,shift=shift,limb=limb,rtol=1e-8,output=list(o)));save();assert o[2]and o[9],raw[-1]
 return cache[key]
for limb in [0.,.5]:
 for j in [0,1,2]:
  sweep=[]
  for step in [1e-3,5e-4,2.5e-4]:
   values=[value(j,k*step,limb)for k in [-2,-1,1,2]];weights=[1,-8,8,-1];fd=sum(w*v[0]for w,v in zip(weights,values))/(12*step);error=sum(abs(w)*v[1]for w,v in zip(weights,values))/(12*step);sweep.append(dict(step=step,fd=fd,propagated_value_error=error));print(limb,j,step,fd,error,flush=True)
  for old in [r for r in base if r['p']==p and r['limb']==limb]:
   g=old['output']['1'][10+j];ref=sweep[-1]['fd'];budget=1e-4+2e-4*abs(ref);uncertainty=abs(sweep[-1]['fd']-sweep[-2]['fd'])+sweep[-1]['propagated_value_error']+sweep[-2]['propagated_value_error'];rows.append(dict(limb=limb,parameter=j,rtol=old['rtol'],gradient=g,sweep=sweep,budget=budget,reference_uncertainty=uncertainty,pass_reference=uncertainty<budget*.5,pass_gradient=abs(g-ref)+uncertainty<=budget));save()
print('PASS references',sum(r['pass_reference']for r in rows),'gradients',sum(r['pass_gradient']for r in rows),'/',len(rows),flush=True)
