from pathlib import Path
import sys
mode=sys.argv[1]
code=Path('evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0]
if mode=='before':code=code.replace("ROOT/'build-point-selector'","ROOT/'evidence/algebraic_lom_20261019/before-disks-package'")
exec(compile(code,'parity_setup','exec'))
arrays={}
for profile in ['uniform','paper_ld']:
 for d in info['datasets']:
  ld=0. if profile=='uniform' else coeff[d['band']];c=model(ld);a=c(epochs[d['name']],p,with_diagnostics=True);key=d['name']+'__'+profile
  arrays[key]=np.asarray(a.magnifications)
  for flag in ['value_converged','support_required','support_certified','seed_support_proven']:
   arrays[key+'__'+flag]=np.asarray(getattr(a,flag))
np.savez_compressed(HERE/(mode+'-disks-parity.npz'),**arrays)
(HERE/(mode+'-disks-parity.json')).write_text(json.dumps({'native_sha256':hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest(),'n':sum(d['n'] for d in info['datasets']),'profiles':2}))
