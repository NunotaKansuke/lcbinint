import ctypes as C,json
from pathlib import Path
P=Path(__file__).resolve().parent;l=C.CDLL(str(P/'ordinary-all-moment-stream.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.ordinary_moment_counts.argtypes=[C.POINTER(C.c_double)];rows=[]
for name,p in [('contact',[.1,.15,.15,.2,.08,1.,-.4,.6]),('large',[.1258549239677236,.06379371886791989,.3,.2,.08,1.,-.4,.6])]:
 for tol in [.001,.0001]:
  h=l.create();o=(C.c_double*24)();c=(C.c_double*8)();l.reset_ordinary_moment_counts();l.evaluate(h,(C.c_double*8)(*p),.5,tol,2,o);l.ordinary_moment_counts(c);l.destroy(h);row=dict(case=name,rtol=tol,counts=dict(zip(['attempts','canonical_packets','scalar_models','midpoint_pass','residual_pass','area_pass','scalar_nodes','accepted'],map(int,c))),output=list(o));rows.append(row);print(name,tol,row['counts'])
(P/'ordinary-moment-counts.json').write_text(json.dumps(rows,indent=2)+'\n')
