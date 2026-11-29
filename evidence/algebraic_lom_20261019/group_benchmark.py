from pathlib import Path
import sys
mode=sys.argv[1]
code=Path('evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0]
if mode=='before':code=code.replace("ROOT/'build-point-selector'","ROOT/'evidence/algebraic_lom_20261019/before-disks-package'")
exec(compile(code,'group_setup','exec'))
rows=[];arrays={}
for profile in ['uniform','paper_ld']:
 groups={}
 for d in info['datasets']:
  ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append(epochs[d['name']])
 models=[model(ld) for ld in sorted(groups)];times=[np.concatenate(groups[ld]) for ld in sorted(groups)]
 def call(gradient=False):return [c(t,p,with_gradient=gradient) for c,t in zip(models,times)]
 vals=call();grads=call(True)
 for index,(v,g) in enumerate(zip(vals,grads)):
  arrays[profile+f'__{index}__mu']=np.asarray(v.magnifications);arrays[profile+f'__{index}__gradient']=np.asarray(g.gradients)
 row={'profile':profile,'n':sum(len(t) for t in times),'value':timing(call),'full_jacobian':timing(lambda:call(True),3),'names':grads[0].gradient_parameters};rows.append(row);print(mode,row,flush=True)
(HERE/(mode+'-group-benchmark.json')).write_text(json.dumps({'rows':rows,'native_sha256':hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest()},indent=2)+'\n')
np.savez_compressed(HERE/(mode+'-group-values.npz'),**arrays)
