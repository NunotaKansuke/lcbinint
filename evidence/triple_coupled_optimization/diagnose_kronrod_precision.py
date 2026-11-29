import ctypes as C,json,os
from pathlib import Path
P=Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(P/'kronrod-diagnostic.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p]
for name in ['evaluate_charted','evaluate_quad_uniform']:getattr(l,name).argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
data=json.loads((P/'kronrod15-stream-broad.json').read_text())['rows'];r=next(x for x in data if x['base']==0 and x['repeat']==1 and x['limb']==0 and x['rtol']==1e-3);rows=[]
for name in ['evaluate_charted','evaluate_quad_uniform']:
 h=l.create();o=(C.c_double*24)();getattr(l,name)(h,(C.c_double*8)(*r['p']),0.,1e-3,8.,3,o);l.destroy(h);rows.append(dict(route=name,output=list(o)));print(name,'gradient',list(o[12:20]),'refinements',o[8],flush=True)
delta=[x-y for x,y in zip(rows[1]['output'][12:20],rows[0]['output'][12:20])];print('Q minus Double',delta,flush=True);(P/'kronrod-precision-diagnosis.json').write_text(json.dumps(dict(fixture=r,rows=rows,delta=delta,note='Diagnostic recomputes uniform endpoint solves and the complete material/Jacobian contribution in Q at the same Double radii. Geometry/refinement/value quadrature remain incumbent.'),indent=2))
