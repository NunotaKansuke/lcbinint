import ctypes as C,json
from pathlib import Path
P=Path(__file__).resolve().parent;data=json.loads((P.parent/'triple_primal_tangent/broad-gate025.json').read_text());l=C.CDLL(str(P/'coupled-final.so'));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];rows=[]
for row in data['rows']:
 r=dict(row);r['previous_output']=r['after'];r['previous_pass']=r['pass_after'];h=l.create();o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*r['p']),r['limb'],r['rtol'],2,o);l.destroy(h);r['after']=list(o);r['ratio']=max(abs(x-y)/(1e-4+2e-4*abs(y))for x,y in zip(o[12:20],r['reference'][12:20]));r['valid']=bool(o[2]and o[3]and o[4]and r['reference'][2]and r['reference'][3]and r['reference'][4]);r['pass_after']=r['valid']and r['ratio']<=1;rows.append(r)
(P/'coupled-broad.json').write_text(json.dumps(dict(seed=data['seed'],rows=rows,note='Saved strict-gradient reference is a comparator, not an adjudicated oracle; prior low-mass LD discrepancies remain unresolved.'),indent=2)+'\n')
print('PASS coupled',sum(r['pass_after']for r in rows),'/',len(rows),'previous',sum(r['previous_pass']for r in rows),'newly failing',sum(r['previous_pass']and not r['pass_after']for r in rows))
for r in rows:
 if not r['pass_after']:print('MISMATCH',r['base'],r['repeat'],r['limb'],r['rtol'],r['ratio'],bool(r['after'][2]))
