from pathlib import Path
import json,hashlib
import numpy as np
h=Path(__file__).resolve().parent
before=json.loads((h/'before.json').read_text());after=json.loads((h/'optimized.json').read_text());rows=[]
def index(data):return {(r['dataset'],r['profile'],r['route']):r for r in data['rows']}
a=index(before);b=index(after)
for k,x in a.items():
 if k[2]!='ordinary':continue
 y=b[k];jit=b[k[:2]+('jit',)]
 rows.append({'dataset':k[0],'profile':k[1],'n':x['n'],'before_ms':x['median_ms'],'optimized_ms':y['median_ms'],'jit_ms':jit['median_ms'],'speedup':x['median_ms']/y['median_ms'],'optimized_over_jit':y['median_ms']/jit['median_ms']})
x=np.load(h/'before-values.npz');y=np.load(h/'optimized-values.npz');z=np.load(h/'before-flags.npz');w=np.load(h/'optimized-flags.npz')
value_exact=all(np.array_equal(x[k],y[k]) for k in x.files);flags_exact=all(np.array_equal(z[k],w[k]) for k in z.files)
assert value_exact and flags_exact
for k in y.files:
 if k.endswith('__ordinary'):
  np.testing.assert_array_equal(y[k],y[k.removesuffix('__ordinary')+'__diagnostics'])
  np.testing.assert_allclose(y[k],y[k.removesuffix('__ordinary')+'__jit'],rtol=1e-9,atol=1e-9)
q=lambda v:dict(zip(['q25','median','q75'],np.quantile(v,[.25,.5,.75]).tolist()))
summary={'physics':after['physics'],'real_epochs_per_profile':77843,'conditions':len(rows),'repetitions':after['repetitions'],'real_values_bitwise_equal_to_before':value_exact,'real_flags_equal_to_before':flags_exact,'rows':rows,'by_profile':{p:{'speedup':q([r['speedup'] for r in rows if r['profile']==p]),'optimized_time_over_jit':q([r['optimized_over_jit'] for r in rows if r['profile']==p]),'ordinary_faster_than_jit_datasets':sum(r['optimized_over_jit']<1 for r in rows if r['profile']==p)} for p in ['uniform','paper_ld']}}
x=np.load(h/'synthetic-before-values.npz');y=np.load(h/'synthetic-optimized-values.npz');z=np.load(h/'synthetic-before-flags.npz');w=np.load(h/'synthetic-optimized-flags.npz');assert all(np.array_equal(x[k],y[k]) for k in x.files);assert all(np.array_equal(z[k],w[k]) for k in z.files)
a=json.loads((h/'synthetic-before.json').read_text())['rows'];b=json.loads((h/'synthetic-optimized.json').read_text())['rows'];summary['synthetic']={'conditions':len(a),'values_bitwise_equal_to_before':True,'flags_equal_to_before':True,'speedup_by_profile':{p:q([x['median_ms']/y['median_ms'] for x,y in zip(a,b) if x['profile']==p]) for p in ['uniform','linear_ld05']}}
(h/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
