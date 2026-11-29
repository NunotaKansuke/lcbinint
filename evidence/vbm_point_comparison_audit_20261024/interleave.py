import pathlib,json,ctypes as C,os,random,statistics,math
import VBMicrolensing
P=pathlib.Path(__file__).resolve().parent;os.sched_setaffinity(0,{0})
class Out(C.Structure):_fields_=[('mu',C.c_double),('error',C.c_double),('seconds',C.c_double),('samples',C.c_int),('annuli',C.c_int),('converged',C.c_int)]
lib=C.CDLL(str(P/'kernel.so'));lib.vbm_create.restype=C.c_void_p;lib.vbm_create.argtypes=[C.c_int,C.POINTER(C.c_double)];lib.vbm_destroy.argtypes=[C.c_void_p];lib.vbm_point.argtypes=[C.c_void_p]+[C.c_double]*5+[C.c_int,C.POINTER(Out)]
rows=[];raw=[]
for name in ['regular','planet','far']:
 for method,m in [('Singlepoly',0),('Multipoly',1),('Nopoly',2)]:
  for tol in [.001,.0001]:
   d=json.loads((P/'rows'/f'{name}-{method}-r{tol}-u0.5-route1.json').read_text());c=d['case'];g=(C.c_double*9)(*[v for xy,w in zip(c['lenses'],c['masses']) for v in (*xy,w)]);b=lib.vbm_create(m,g);pairs=[]
   for cycle in range(8):
    for j,source in enumerate([c['source']]+d['sources'][9:]):
     pair={}
     for route in ([0,1] if (cycle+j)%2==0 else [1,0]):
      o=Out();lib.vbm_point(b,*source,c['rho'],.5,tol,route,C.byref(o));pair[str(route)]={k:getattr(o,k) for k,_ in Out._fields_}
     if cycle>0:pairs.append(pair)
   lib.vbm_destroy(b);u=[p['0']['seconds'] for p in pairs];ld=[p['1']['seconds'] for p in pairs];row=dict(case=name,method=method,rtol=tol,pairs=len(pairs),uniform_ms=statistics.median(u)*1000,ld_ms=statistics.median(ld)*1000,ld_over_uniform=statistics.median(p['1']['seconds']/p['0']['seconds'] for p in pairs),all_single_annulus=all(p['1']['annuli']==1 for p in pairs),median_extra_samples=statistics.median(p['1']['samples']-p['0']['samples'] for p in pairs));rows.append(row);raw.append(dict(**row,raw=pairs));print(row,flush=True)
(P/'interleave.json').write_text(json.dumps(dict(rows=rows,raw=raw),indent=2)+'\n')
