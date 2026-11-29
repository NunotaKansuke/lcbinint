import ctypes as C,json,hashlib,sys
from pathlib import Path
P=Path(__file__).resolve().parent;kernel=sys.argv[1]if len(sys.argv)>1 else 'accepted.so';l=C.CDLL(str(P/kernel));l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
p=P/(sys.argv[2]if len(sys.argv)>2 else 'independent-fd-accepted.json');raw=P/'independent-fd-values-accepted.json'
if not raw.exists():p.rename(raw)
data=json.loads(raw.read_text());refs=json.loads((P/'holdout-local-repair.json').read_text())['rows'];gradients={}
for row in data['rows']:
 i=row['index']
 if i not in gradients:
  r=refs[i];c=r['case'];q=(C.c_double*8)(*c['source'],c['rho'],*c['masses'][1:],c['lenses'][1][0],*c['lenses'][2]);h=l.create();o=(C.c_double*24)();l.evaluate(h,q,r['limb'],r['rtol'],2,o);l.destroy(h);gradients[i]=list(o)
 o=gradients[i];assert o[2]and o[3]and o[4];row['analytic']=o[12+row['parameter']];row['gradient_output']=o
 for s in row['steps']:
  s['error']=abs(s['fd']-row['analytic']);s['budget']=1e-4+2e-4*abs(s['fd'])
  assert all(a['output'][2]for a in s['pair']);assert s['error']<=s['budget'],row
 # The accepted kernel changes tangents only. Preserve completed value calls;
 # reevaluate its tangents rather than rerunning those high-accuracy values.
data['analysis']=f'{kernel} analytic gradients reevaluated; reuse raw accepted-kernel finite-difference value pairs (unchanged value implementation). Prior analytic fields remain only in the raw evidence.'
data['kernel_sha256']=hashlib.sha256((P/kernel).read_bytes()).hexdigest();data['raw_values_file']=raw.name;p.write_text(json.dumps(data,indent=2)+'\n');print('PASS',len(data['rows']),'components,',sum(len(r['steps'])for r in data['rows']),'pairs; max ratio',max(s['error']/s['budget']for r in data['rows']for s in r['steps']))
