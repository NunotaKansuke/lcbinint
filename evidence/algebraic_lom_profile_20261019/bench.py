from pathlib import Path
import json,hashlib
root=Path.cwd();e=root/'evidence/algebraic_lom_profile_20261019'
exec(compile((root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
rows=[]
for orbit in ['static','kepler']:
 for ld in [0.,.5281]:
  c=model(ld,orbit=orbit);t=np.concatenate([epochs[d['name']] for d in info['datasets']]);v=c(t,p,with_gradient=True)
  row={'orbit':orbit,'ld':ld,'value':timing(lambda:c(t,p)),'full_jacobian':timing(lambda:c(t,p,with_gradient=True),3)}
  rows.append(row);np.savez_compressed(e/f'{orbit}-{ld}.npz',mu=v.magnifications,gradient=v.gradients)
  print(row,flush=True)
(e/'timing.json').write_text(json.dumps({'rows':rows,'native_sha256':hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest()},indent=2))
