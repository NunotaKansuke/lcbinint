import ctypes as C,json,os,math,sys
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent.parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(D/sys.argv[1]));l.binary_create.argtypes=[C.POINTER(C.c_double)];l.binary_create.restype=C.c_void_p;l.binary_destroy.argtypes=[C.c_void_p];l.binary_evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];raw=[];rows=[];cache={};target=D/sys.argv[2]
def save():target.write_text(json.dumps(dict(protocol='Fresh scalar5point FD. Value rtol1e-10; up to9 halvings; stop using scalar step stability only. Uncertainty=sum of two consecutive FD changes + propagated errors on three levels. Offline gate1e-4+2e-4abs(ref). Reference must resolve below half gate.',raw=raw,rows=rows),indent=2))
def call(p,mode,tol):
 key=(*p,mode,tol)
 if key in cache:return cache[key]
 h=l.binary_create((C.c_double*5)(*p));assert h;o=(C.c_double*16)();l.binary_evaluate(h,float(sys.argv[3])if len(sys.argv)>3 else 0.,tol,mode,o);l.binary_destroy(h);out=list(o);cache[key]=out;raw.append(dict(p=p,mode=mode,rtol=tol,output=[v if math.isfinite(v)else None for v in out]));save();return out
for index in[14,27,29]:
 p=json.loads((R/f'evidence/binary_triple_broad_cost/case-{index:03d}.json').read_text())['case']['p'];g=call(p,1,1e-3)[10:15]
 for j in range(5):
  base=max(2e-7,p[2]*.002 if j<3 else min(.0002,abs(p[j])*.002));sweep=[];windows=[]
  for level in range(9):
   h=base/2**level;vals=[]
   for k in[-2,-1,1,2]:q=p.copy();q[j]+=k*h;vals.append(call(q,0,1e-10))
   fd=sum(w*v[0]for w,v in zip([1,-8,8,-1],vals))/(12*h);err=sum(abs(w)*v[1]for w,v in zip([1,-8,8,-1],vals))/(12*h);ok=all(v[2]and v[9]and math.isfinite(v[1])for v in vals);sweep.append(dict(step=h,fd=fd,error=err if math.isfinite(err)else None,converged=ok))
   if len(sweep)>=3 and all(s['converged']for s in sweep[-3:]):
    w=sweep[-3:];unc=abs(w[2]['fd']-w[1]['fd'])+abs(w[1]['fd']-w[0]['fd'])+sum(s['error']for s in w);windows.append((unc,level,fd))
    if unc<.1*(1e-4+2e-4*abs(fd)):break
  if windows:
   unc,n,ref=min(windows);budget=1e-4+2e-4*abs(ref);rows.append(dict(case=index,parameter=j,reference=ref,gradient=g[j],uncertainty=unc,budget=budget,resolved=unc<budget/2,passed=unc<budget/2 and abs(g[j]-ref)+unc<=budget,ratio=(abs(g[j]-ref)+unc)/budget,sweep=sweep))
  else:rows.append(dict(case=index,parameter=j,resolved=False,passed=False,sweep=sweep))
  save();print(index,j,rows[-1].get('ratio'),rows[-1]['passed'],flush=True)
