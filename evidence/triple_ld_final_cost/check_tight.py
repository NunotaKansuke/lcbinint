import ctypes as C,os,json,time
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent;dl=C.CDLL('libdl.so.2');dl.dlmopen.argtypes=[C.c_long,C.c_char_p,C.c_int];dl.dlmopen.restype=C.c_void_p;rows=[]
z=.9+.1j;lenses=[0j,1+0j,-.4+.6j];source=z-sum(m/(z-l).conjugate()for m,l in zip([.72,.2,.08],lenses))
for name,file in [('before',R/'evidence/triple_coupled_optimization/final-verified.so'),('after',P/'final.so')]:
 h=dl.dlmopen(-1,os.fsencode(file),os.RTLD_NOW|os.RTLD_LOCAL);a=C.CDLL(str(file),handle=h);a.create.restype=C.c_void_p;a.destroy.argtypes=[C.c_void_p];a.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
 for rho in [.01,.001]:
  for tol in [1e-7,1e-9]:
   p=(C.c_double*8)(source.real,source.imag,rho,.2,.08,1,-.4,.6);s=a.create();o=(C.c_double*24)();print('START',name,rho,tol,flush=True);a.evaluate(s,p,.5,tol,0,o);a.destroy(s);row=dict(engine=name,rho=rho,rtol=tol,out=list(o));rows.append(row);(P/'tight.json').write_text(json.dumps(rows,indent=2));print(name,rho,tol,'converged',o[2],'err',o[1],'quad',o[7],flush=True)
