from pathlib import Path
import json,hashlib
import numpy as np
h=Path(__file__).resolve().parent;root=h.parents[1]
a=json.loads((h/'before.json').read_text());b=json.loads((h/'after.json').read_text());rows=[]
for x,y in zip(a['rows'],b['rows']):
 assert (x['dataset'],x['profile'])==(y['dataset'],y['profile'])
 rows.append({'dataset':x['dataset'],'profile':x['profile'],'before_ms':x['median_ms'],'after_ms':y['median_ms'],'speedup':x['median_ms']/y['median_ms']})
x=np.load(h/'before.npz');y=np.load(h/'after.npz');maxrel=max(float(np.max(abs(x[k]-y[k])/np.maximum(abs(x[k]),1e-300))) for k in x.files if 'magnification' in k)
flags=all(np.array_equal(x[k],y[k]) for k in x.files if 'magnification' not in k)
assert flags;assert maxrel<1e-12
summary={'conditions':len(rows),'epochs_per_profile':77843,'max_relative_value_change':maxrel,'all_flags_identical':flags,'rows':rows,'speedup_by_profile':{p:dict(zip(['q25','median','q75'],np.quantile([r['speedup'] for r in rows if r['profile']==p],[.25,.5,.75]).tolist())) for p in ['uniform','paper_ld']}}
if (h/'ad.json').exists():
 ad=json.loads((h/'ad.json').read_text())['rows'];bykey={(r['dataset'],r['profile']):r for r in ad}
 summary['after_time_over_ad_by_profile']={p:dict(zip(['q25','median','q75'],np.quantile([r['after_ms']/bykey[(r['dataset'],p)]['median_ms'] for r in rows if r['profile']==p],[.25,.5,.75]).tolist())) for p in ['uniform','paper_ld']}
 advals=np.load(h/'ad.npz');summary['max_relative_difference_ad_over_after']={p:max(float(np.max(abs(advals[k]-y[k])/np.maximum(abs(y[k]),1e-300))) for k in advals.files if '__'+p+'__' in k) for p in ['uniform','paper_ld']}
(h/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
paths=['src/lcbinint/magnification/finite_source_magnifier.cpp','build-route-unified/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so','build-point-selector/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so','evidence/kb230598_no_lom_api_20261018/inputs.json','evidence/kb230598_api_comparison_20261018/epochs.npz']
(h/'hashes.json').write_text(json.dumps({p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths},indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
