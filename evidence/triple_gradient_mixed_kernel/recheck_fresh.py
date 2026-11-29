import ctypes as C,json,hashlib,sys
from pathlib import Path
P=Path(__file__).resolve().parent;kernel=sys.argv[1]if len(sys.argv)>1 else 'final.so';raw=P.parent/'triple_gradient_hermite_reuse/fresh-fd.json';data=json.loads(raw.read_text());l=C.CDLL(str(P/kernel));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];rows=[];cache={}
for r in data['rows']:
 for tol in [1e-3,1e-4]:
  key=(r['limb'],tol)
  if key not in cache:
   h=l.create();o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*r['canonical_geometry']),r['limb'],tol,2,o);l.destroy(h);assert o[2]and o[3]and o[4];cache[key]=list(o)
  o=cache[key];q=json.loads(json.dumps(r));q['gradient_rtol']=tol;q['gradient_output']=o;q['analytic']=o[12+r['parameter']]
  for step in q['steps']:
   assert step['converged'];step['error']=abs(q['analytic']-step['finite_difference']);assert step['error']<=step['budget'],q
  rows.append(q)
(P/'fresh-fd-accepted.json').write_text(json.dumps(dict(raw_values_file=raw.name,raw_values_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),value_pair_kernel_sha256=hashlib.sha256((P.parent/'triple_gradient_hermite_reuse/release.so').read_bytes()).hexdigest(),analytic_kernel_sha256=hashlib.sha256((P/kernel).read_bytes()).hexdigest(),note='Unchanged value implementation relative to previous accepted phase; this phase changes derivative replay only. Twelve unique converged value pairs are reused for both requested gradient tolerances.',unique_value_pairs=12,rows=rows),indent=2))
print('PASS',len(rows),'analytic conditions,',sum(len(r['steps'])for r in rows),'comparisons against 12 unique new FD pairs')
