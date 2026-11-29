import ctypes as C,json,os,sys,random,time
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});dl=C.CDLL('libdl.so.2');dl.dlmopen.argtypes=[C.c_long,C.c_char_p,C.c_int];dl.dlmopen.restype=C.c_void_p;libs={}
for key,path in [('before',P.parent/'triple_root_pair/critical-end16.so'),('after',P/sys.argv[1])]:
 h=dl.dlmopen(-1,os.fsencode(path),os.RTLD_NOW|os.RTLD_LOCAL);assert h;l=C.CDLL(str(path),handle=h);l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];libs[key]=l
rng=random.Random(20261027);bases=[[.1,.15,.15,.2,.08,1.,-.4,.6],[.1258549239677236,.06379371886791989,.3,.2,.08,1.,-.4,.6],[.12,.17,.12,.2,.08,1.,-.4,.6],[.12,.08,.25,.08,.02,1.25,-.6,.4],[.1,.15,.1,.3,.3,1.,-.2,.9]];rows=[]
def call(which,p,u,tol,mode):
 l=libs[which];h=l.create();o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*p),u,tol,mode,o);l.destroy(h);return list(o)
for b,base in enumerate(bases):
 for repeat in range(4):
  p=base[:];p[0]+=base[2]*rng.uniform(-.08,.08);p[1]+=base[2]*rng.uniform(-.08,.08);p[2]*=rng.uniform(.92,1.08)
  p[3]*=rng.uniform(.97,1.03);p[4]*=rng.uniform(.97,1.03)
  for j in [5,6,7]:p[j]+=rng.uniform(-.02,.02)
  for u in [0.,.5,1.]:
   ref=call('before',p,u,6e-7,1)
   for tol in [1e-3,1e-4]:
    before=call('before',p,u,tol,2);after=call('after',p,u,tol,2)
    def ratio(o):return max(abs(x-y)/(1e-4+2e-4*abs(y))for x,y in zip(o[12:20],ref[12:20]))
    valid=bool(all(o[2]and o[3]and o[4]for o in [ref,before,after]));a,before_ratio=ratio(after),ratio(before)
    row=dict(base=b,repeat=repeat,p=p,limb=u,rtol=tol,reference=ref,before=before,after=after,valid=valid,ratio=a,before_ratio=before_ratio,pass_after=valid and a<=1,pass_before=valid and before_ratio<=1,value_identical=before[:4]==after[:4]);rows.append(row)
    (P/sys.argv[2]).write_text(json.dumps(dict(seed=20261027,rows=rows),indent=2));print(b,repeat,u,tol,valid,round(a,4),round(before_ratio,4),flush=True)
print('PASS after',sum(r['pass_after']for r in rows),'/',len(rows),'before',sum(r['pass_before']for r in rows),'regressions',sum(r['pass_before']and not r['pass_after']for r in rows),flush=True)
