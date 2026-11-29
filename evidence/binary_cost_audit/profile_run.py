import ctypes as C,json,os,sys
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent.parent;os.sched_setaffinity(0,{0});l=C.CDLL(str(D/('profile-detect.so'if len(sys.argv)>1 else 'profile.so')));l.binary_create.argtypes=[C.POINTER(C.c_double),C.c_int];l.binary_create.restype=C.c_void_p;l.binary_evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.binary_destroy.argtypes=[C.c_void_p];l.audit_cost.argtypes=[C.POINTER(C.c_double)];rows=[]
for i in[2,15,23,25]:
 c=json.loads((R/f'evidence/binary_triple_broad_cost/case-{i:03d}.json').read_text())['case'];h=l.binary_create((C.c_double*5)(*c['p']),0)
 for u in[0.,.5]:
  o=(C.c_double*16)();l.binary_evaluate(h,u,.001,1,o);cost=(C.c_double*4)();l.audit_cost(cost);r=dict(case_id=i,limb=u,initial_frontier_ms=cost[0],total_fused_ms=cost[1],gaussian_replay_ms=cost[2],geometry_detect_ms=cost[3],output=list(o));rows.append(r);print(r,flush=True)
 l.binary_destroy(h)
(D/('profile-detect-results.json'if len(sys.argv)>1 else 'profile-results.json')).write_text(json.dumps(rows,indent=2))
