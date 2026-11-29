import ctypes as C,json,os,time,statistics as S,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent.parent;os.sched_setaffinity(0,{0})
dl=C.CDLL('libdl.so.2');dl.dlmopen.argtypes=[C.c_long,C.c_char_p,C.c_int];dl.dlmopen.restype=C.c_void_p
paths={'current':R/'evidence/strict_path_removal_20261028/triple-final.so','mixed':R/'evidence/triple_fejer_investigation/fejer-mixed.so','fejer':D/'first-order-fejer-native.so'};libs={}
for k,p in paths.items():
 h=dl.dlmopen(-1,os.fsencode(p),os.RTLD_NOW|os.RTLD_LOCAL);assert h;l=C.CDLL(str(p),handle=h);l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.reason.argtypes=[C.c_void_p];l.reason.restype=C.c_char_p;libs[k]=l
rows=[]
for ref in json.loads((R/'evidence/triple_post_cleanup_performance/results.json').read_text())['rows']:
 p=[*ref['source'],ref['rho'],.2,.08,1,-.4,.6]
 for mode in [0,1]:
  outputs={}
  for k in ['current','fejer']:
   h=libs[k].create();o=(C.c_double*24)();libs[k].evaluate(h,(C.c_double*8)(*p),ref['limb'],ref['rtol'],mode,o);libs[k].destroy(h);outputs[k]=list(o)
  indices=list(range(20))+[22,23];differences=[j for j in indices if outputs['current'][j]!=outputs['fejer'][j]]
  rows.append(dict(p=p,limb=ref['limb'],rtol=ref['rtol'],mode=mode,differences=differences,outputs=outputs))
(D/'default-parity.json').write_text(json.dumps(dict(rows=rows),indent=2))
assert all(not r['differences']for r in rows),[(r['p'],r['differences'])for r in rows if r['differences']]
print('PASS',len(rows),'bitwise-identical default scalar/gradient outputs and work counts')
