from pathlib import Path
source=Path('evidence/enclosure_arithmetic_20261020/worker.py').read_text().split('np.savez_compressed')[0]
exec(compile(source,'benchmark_qvariant_setup','exec'))
rows=[]
for (orbit,profile),(native,vg,variants) in registry.items():
 for i,v in enumerate(variants):
  value,gradient=block(vg(v))
  assert np.isfinite(np.asarray(value)).all()
  assert np.isfinite(np.asarray(gradient)).all()
  rows.append({'orbit':orbit,'profile':profile,'variant':i+1,'q':float(v[names.index('q')]),'value':float(value),'gradient':np.asarray(gradient).tolist()})
 print('PASS q variants',orbit,profile,flush=True)
(e/'qvariant-gate.json').write_text(json.dumps({'passed':True,'n':len(rows),'rows':rows},indent=2)+'\n')
