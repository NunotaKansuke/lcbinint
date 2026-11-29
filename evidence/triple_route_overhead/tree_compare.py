import subprocess,json,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
rows={m:[] for m in ['before','after']}
for i in range(6):
 for m in (['before','after'] if i%2 else ['after','before']):
  out=subprocess.check_output(['taskset','-c','0',str(P/f'tree-{m}')],text=True)
  z={}
  for line in out.splitlines():
   kind,ms,_,accepted=line.split();z[kind]=dict(ms=float(ms),accepted=int(accepted))
  rows[m].append(z)
r=dict(samples=rows,median_ms={m:{k:statistics.median(z[k]['ms']for z in rows[m])for k in ['warm','changed']}for m in rows},protocol='Six rotated serial before/after process pairs on CPU0; C++ steady-clock elapsed milliseconds for 129 caustic-clearance queries, 40 curves each, first two discarded. Changed curves alternate separation 1/1.0001; no flux, support-plan construction or Python included. Wall-time results remain sensitive to external load.')
(P/'tree-comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(r['median_ms'])
