import ctypes as C,pathlib,json,os
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
l=C.CDLL(str(P/'stages.so'));l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)]
def evaluate(p,limb,tol):
 x,y,rho,m1,m2,a,bx,by=p;g=(C.c_double*9)(0,0,1-m1-m2,a,0,m1,bx,by,m2);state=l.create(g);out=(C.c_double*30)();l.stages(state,3,x,y,rho,limb,tol,out);l.destroy(state);return list(out)
rows=[]
for limb in [0.,.5]:
 for tol in [.001,.0001]:
  p=[.1,.15,.3,.2,.08,1.,-.4,.6];g=evaluate(p,limb,tol)
  for j in range(8):
   for h in [1e-4,3e-5,1e-5]:
    a=list(p);b=list(p);a[j]+=h;b[j]-=h;va=evaluate(a,limb,tol);vb=evaluate(b,limb,tol);fd=(va[2]-vb[2])/(2*h)
    rows.append(dict(limb=limb,rtol=tol,parameter=j,h=h,analytic=g[12+j],discrete_fd=fd,difference=abs(fd-g[12+j]),nominal=g,plus=va,minus=vb,same_counts=va[6:12]==vb[6:12]==g[6:12]))
P.joinpath('discrete-fd.json').write_text(json.dumps(dict(rows=rows),indent=2))
for r in rows:
 if r['parameter']==1:print(r['limb'],r['rtol'],r['h'],r['analytic'],r['discrete_fd'],r['same_counts'])
