import ctypes as C,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;l=C.CDLL(str(P/sys.argv[1]));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];data=json.loads((P/'broad-gate05.json').read_text());rows=[]
for r in data['rows']:
 h=l.create();o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*r['p']),r['limb'],r['rtol'],2,o);l.destroy(h);r['after']=list(o);r['ratio']=max(abs(x-y)/(1e-4+2e-4*abs(y))for x,y in zip(o[12:20],r['reference'][12:20]));r['valid']=bool(o[2]and o[3]and o[4]and r['reference'][2]and r['reference'][3]and r['reference'][4]);r['pass_after']=r['valid']and r['ratio']<=1;r['value_identical']=list(o[:4])==r['before'][:4];rows.append(r)
(P/sys.argv[2]).write_text(json.dumps(dict(seed=data['seed'],rows=rows,note='Original strict-gradient and primal calls reused; only candidate tangent changed.'),indent=2));print('PASS after',sum(r['pass_after']for r in rows),'/',len(rows),'before',sum(r['pass_before']for r in rows),'regressions',sum(r['pass_before']and not r['pass_after']for r in rows));
for r in rows:
 if r['pass_before']and not r['pass_after']:print('REGRESSION',r['base'],r['repeat'],r['limb'],r['rtol'],r['ratio'])
