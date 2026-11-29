import ctypes as C,json,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent;l=C.CDLL(str(P.parent/'triple_root_pair/critical-end16.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];saved=json.loads((P/'broad-gate05.json').read_text())['rows'];rows=[]
for repeat,j in [(0,5),(2,4)]:
 r=next(r for r in saved if r['base']==3 and r['repeat']==repeat and r['limb']==1 and r['rtol']==1e-4);p=r['p']
 for h in [3e-5,1e-5,3e-6]:
  pair=[]
  for sign in [-1,1]:
   z=p[:];z[j]+=sign*h;state=l.create();o=(C.c_double*24)();t=time.monotonic();l.evaluate(state,(C.c_double*8)(*z),1.,2e-12,0,o);l.destroy(state);pair.append(dict(p=z,output=list(o),wall_seconds=time.monotonic()-t))
  fd=(pair[1]['output'][0]-pair[0]['output'][0])/(2*h);unc=(pair[0]['output'][1]+pair[1]['output'][1])/(2*h)
  row=dict(repeat=repeat,parameter=j,h=h,pair=pair,fd=fd,estimated_fd_uncertainty=unc,strict_gradient=r['reference'][12+j],before_gradient=r['before'][12+j],candidate_gradient=r['after'][12+j]);rows.append(row);(P/'fd-broad-failures.json').write_text(json.dumps(dict(rows=rows),indent=2));print(repeat,j,h,'fd',fd,'unc',unc,'strict',row['strict_gradient'],'before',row['before_gradient'],'conv',[z['output'][2]for z in pair],flush=True)
