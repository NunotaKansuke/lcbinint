import json,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
out=[]
for name in ['interleaved.json','interleaved-wide.json']:
 if not (P/name).exists():continue
 data=json.loads((P/name).read_text())
 for row in data['rows']:
  e=row['engines'];z=dict(dataset=name,condition=row['condition'],engines={})
  for mode in ['value','gradient']:
   a=e['before_'+mode];b=e[mode]
   z['engines'][mode]=dict(before_ms=a['warm_median_ms'],after_ms=b['warm_median_ms'],before_cold=a['cold_total_ms'],after_cold=b['cold_total_ms'],before_changed=a['changed_median_ms'],after_changed=b['changed_median_ms'],max_relative_change=float(np.max(np.abs(np.array(a['diagnostic']['output']['mu'])/b['diagnostic']['output']['mu']-1))),same_routes=a['diagnostic']['output']['routes']==b['diagnostic']['output']['routes'])
  for mode in ['SinglePoly','MultiPoly','NoPoly']:z['engines'][mode]=e[mode]['warm_median_ms']
  out.append(z)
(P/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
for z in out:
 print(z['dataset'],z['condition']['limb'],z['condition']['rtol'])
 for m in ['value','gradient']:
  e=z['engines'][m];print(m,'warm',round(e['before_ms'],3),round(e['after_ms'],3),'cold',round(e['before_cold'],3),round(e['after_cold'],3),'changed',round(e['before_changed'],3),round(e['after_changed'],3),'rel',e['max_relative_change'],'routes',e['same_routes'])
