from pathlib import Path
import numpy as np,json
r=Path.cwd();e=r/'evidence/radial_band_handoff_20261020';info=json.loads((r/'evidence/kb230598_api_comparison_20261018/inputs.json').read_text());epochs=np.load(r/'evidence/kb230598_api_comparison_20261018/epochs.npz');a=np.load(e/'baseline-phase2-values.npz');b=np.load(e/'candidate-phase2-values.npz');coeff={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025};known=set();union=set()
for profile in ['uniform','paper_ld']:
 groups={}
 for d in info['datasets']:groups.setdefault(0. if profile=='uniform' else coeff[d['band']],[]).append(epochs[d['name']])
 for i,ld in enumerate(sorted(groups)):
  t=np.concatenate(groups[ld]);key=f'kepler__{profile}__{i}__jacobian';times=set(t[np.any(a[key]!=b[key],axis=1)].tolist());union|=times
  if profile=='uniform':known|=times
(e/'gradient-epoch-coverage.json').write_text(json.dumps({'uniform_unique_epochs':len(known),'all_LD_unique_epochs':len(union),'additional':sorted(union-known)},indent=2)+'\n')
print('changed-gradient epochs',len(union),flush=True)
