import ctypes as C,json,sys,math,os
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0});lib=P/sys.argv[1];a=C.CDLL(str(lib));a.create.restype=C.c_void_p;a.destroy.argtypes=[C.c_void_p];a.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
rows=[]; data=json.loads((R/'evidence/triple_speed_comparison_20261028/results.json').read_text())
for r in data['rows']:
 p=[*r['source'],r['rho'],.2,.08,1,-.4,.6];h=a.create();o=(C.c_double*24)();a.evaluate(h,(C.c_double*8)(*p),r['limb'],r['rtol'],0,o);a.destroy(h);diff=max(abs(o[0]-v)/abs(v) for v in r['references'].values());rows.append(dict(p=p,u=r['limb'],rtol=r['rtol'],out=list(o),relative_difference=diff,passed=bool(o[2]and o[3]and diff<=r['rtol'])))
for r in json.loads((R/'evidence/triple_primal_tangent/broad-gate025.json').read_text())['rows']:
 h=a.create();o=(C.c_double*24)();a.evaluate(h,(C.c_double*8)(*r['p']),r['limb'],r['rtol'],0,o);a.destroy(h);diff=abs(o[0]-r['reference'][0])/abs(r['reference'][0]);rows.append(dict(p=r['p'],u=r['limb'],rtol=r['rtol'],out=list(o),relative_difference=diff,passed=bool(o[2]and o[3]and diff<=r['rtol'])))
(P/sys.argv[2]).write_text(json.dumps(dict(rows=rows),indent=2));print('PASS',sum(r['passed']for r in rows),'/',len(rows));assert all(r['passed']for r in rows),[r for r in rows if not r['passed']]
