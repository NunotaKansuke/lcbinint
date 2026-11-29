import ctypes as C,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
library=P/'coupled-final.so';lib=C.CDLL(str(library));lib.create.restype=C.c_void_p;lib.destroy.argtypes=[C.c_void_p];lib.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
refs=json.loads((P.parent/'triple_ld_local_precision/gradient-recheck/finite-difference.json').read_text())['rows'];cache={};rows=[]
for ref in refs:
 for tol in [1e-3,1e-4]:
  key=(ref['case'],ref['limb'],tol)
  if key not in cache:
   X,Y,rho=(.1,.15,.15)if ref['case']=='contact'else(.1258549239677236,.06379371886791989,.3)
   args=(C.c_double*8)(X,Y,rho,.2,.08,1.,-.4,.6);h=lib.create();out=(C.c_double*24)();lib.evaluate(h,args,ref['limb'],tol,2,out);lib.destroy(h);assert out[2]and out[3]and out[4]
   g=list(out[12:20]);rotation=g[0]*Y-g[1]*X+g[6]*.6-g[7]*(-.4)
   values=[g[0],g[1],g[2],g[3],g[4],-g[0]-g[5]-g[6],-g[1]-rotation-g[7],g[5],rotation,g[6],g[7]]
   cache[key]=dict(zip(['source_x','source_y','rho','m1','m2','lens0_x','lens0_y','lens1_x','lens1_y','lens2_x','lens2_y'],values))
  value=cache[key][ref['parameter']];fd=ref['finite_difference_step_sweep'][-1]['fd'];budget=1e-4+2e-4*abs(fd);rows.append(dict(case=ref['case'],limb=ref['limb'],rtol=tol,parameter=ref['parameter'],analytic=value,reference=fd,error=abs(value-fd),budget=budget));assert abs(value-fd)<=budget,rows[-1]
(P/'coupled-physical.json').write_text(json.dumps(dict(route='integrate_coupled C ABI, explicit analytic pullback for lens0=0 and lens1=1',kernel_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),rows=rows),indent=2)+'\n')
print('PASS',len(rows),'physical components; max ratio',max(r['error']/r['budget']for r in rows))
