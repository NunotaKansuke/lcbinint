import json,csv,statistics
from pathlib import Path
P=Path(__file__).resolve().parent;rows=[];conditions=[]
for f in sorted((P/'timing-rows').glob('*.json')):
 if f.name.endswith('.failed.json'):continue
 z=json.loads(f.read_text());c=z['condition'];engines=z['engines']
 conditions.append(dict(name=c['name'],limb=c['limb'],rtol=c['rtol'],value_reduction=1-engines['value']['warm_median_ms']/engines['before_value']['warm_median_ms'],gradient_reduction=1-engines['gradient']['warm_median_ms']/engines['before_gradient']['warm_median_ms'],engines={e:d['warm_median_ms']for e,d in engines.items()}))
 for e,d in engines.items():
  rows.append(dict(case=c['name'],limb=c['limb'],rtol=c['rtol'],engine=e,warm_ms=d['warm_median_ms'],cold_ms=d['cold_total_ms'],changed_ms=d['changed_median_ms'],native_sha256=d['native_sha256']))
with (P/'timing-summary.csv').open('w')as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=dict(conditions=len(conditions),median_value_reduction=statistics.median(c['value_reduction']for c in conditions),median_gradient_reduction=statistics.median(c['gradient_reduction']for c in conditions),conditions_detail=conditions)
(P/'timing-summary.json').write_text(json.dumps(summary,indent=2));print('conditions',len(conditions),'value_reduction',summary['median_value_reduction'],'gradient_reduction',summary['median_gradient_reduction'])
