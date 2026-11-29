import ctypes as C,json,sys,os
from pathlib import Path
P=Path(__file__).resolve().parent.parent/"triple_coupled_optimization";data=json.loads((P.parent/'triple_primal_tangent/broad-gate025.json').read_text());l=C.CDLL(str(P/sys.argv[1]));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];l.evaluate_controlled.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_double,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_double)]
def controlled(h,p,u,t,m,o):
 l.evaluate_controlled(h,p,u,t,float(os.environ.get('FEJER_WIDTH','1')),int(os.environ.get('FEJER_MIN','3')),float(os.environ.get('FEJER_ANGULAR','1')),6,o)
rows=[]
for row in data['rows']:
 r=dict(row);r['previous_output']=r['after'];r['previous_pass']=r['pass_after'];h=l.create();o=(C.c_double*24)();controlled(h,(C.c_double*8)(*r['p']),r['limb'],r['rtol'],2,o);l.destroy(h);r['after']=list(o);r['ratio']=max(abs(x-y)/(1e-4+2e-4*abs(y))for x,y in zip(o[12:20],r['reference'][12:20]));r['valid']=bool(o[2]and o[3]and o[4]and r['reference'][2]and r['reference'][3]and r['reference'][4]);r['pass_after']=r['valid']and r['ratio']<=1;rows.append(r)
(P/sys.argv[2]).write_text(json.dumps(dict(seed=data['seed'],rows=rows,note='Saved strict-gradient reference is a comparator, not an adjudicated oracle; prior low-mass LD discrepancies remain unresolved.'),indent=2)+'\n')
print('PASS coupled',sum(r['pass_after']for r in rows),'/',len(rows),'previous',sum(r['previous_pass']for r in rows),'newly failing',sum(r['previous_pass']and not r['pass_after']for r in rows))
for r in rows:
 if not r['pass_after']:print('MISMATCH',r['base'],r['repeat'],r['limb'],r['rtol'],r['ratio'],bool(r['after'][2]))
