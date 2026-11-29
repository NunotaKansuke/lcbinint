import ctypes as C,json,os
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'binary-precise-kernel.so'));l.binary_create.argtypes=[C.POINTER(C.c_double)];l.binary_create.restype=C.c_void_p;l.binary_destroy.argtypes=[C.c_void_p];l.binary_evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
data=json.loads((P/'binary-contact-benchmark.json').read_text());cache={};rows=[]
for row in data['rows']:
 p=row['p'];key=tuple(p)
 if key not in cache:
  cache[key]={}
  for j in range(5):
   for h in [1e-5,3e-6]:
    outputs={}
    for sign in [-1,1]:
     shifted=p.copy();shifted[j]+=sign*h;s=l.binary_create((C.c_double*5)(*shifted));assert s,(p,j,h,sign)
     for limb in [0.,.5]:
      out=(C.c_double*16)();l.binary_evaluate(s,limb,1e-11,2,out);assert out[2]and out[9],(p,j,h,sign,limb,list(out));outputs[sign,limb]=list(out)
     l.binary_destroy(s)
    for limb in [0.,.5]:cache[key][j,h,limb]=dict(fd=(outputs[1,limb][0]-outputs[-1,limb][0])/(2*h),estimated_error=(outputs[1,limb][1]+outputs[-1,limb][1])/(2*h),values={str(sign):outputs[sign,limb]for sign in [-1,1]})
 for j in range(5):
  sweep=[dict(step=h,**cache[key][j,h,row['limb']])for h in [1e-5,3e-6]];g=row['output']['1'][10+j];fd=sweep[-1]['fd'];budget=1e-4+2e-4*abs(fd);r=dict(p=p,limb=row['limb'],rtol=row['rtol'],parameter=j,gradient=g,sweep=sweep,budget=budget,passed=abs(g-fd)<=budget);rows.append(r)
 print(p[2],row['limb'],row['rtol'],sum(r['passed']for r in rows[-5:]),'/5',flush=True)
(P/'binary-gradient-fd.json').write_text(json.dumps(dict(note='Scalar-value central differences, independent of fused tangent, two step sizes and1e-11 relative value tolerance; all raw frontier flags preserved.',rows=rows),indent=2));print('PASS',sum(r['passed']for r in rows),'/',len(rows),flush=True)
