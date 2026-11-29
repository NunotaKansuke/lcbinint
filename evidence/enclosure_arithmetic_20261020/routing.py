from pathlib import Path
import json
r=Path.cwd();e=r/'evidence/enclosure_arithmetic_20261020'
exec(compile((r/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'route_setup','exec'))
routing=[]
for orbit in ['static','kepler']:
 for profile in ['uniform','paper_ld']:
  groups={}
  for dataset in info['datasets']:
   limb=0.0 if profile=='uniform' else coeff[dataset['band']]
   groups.setdefault(limb,[]).append(epochs[dataset['name']])
  counts={};total=converged=seeds=certified=valid_gradients=0
  for limb,items in sorted(groups.items()):
   value=model(limb,orbit=orbit)(np.concatenate(items),p,with_diagnostics=True)
   derivative=model(limb,orbit=orbit)(np.concatenate(items),p,with_gradient=True)
   assert np.isfinite(derivative.gradients).all()
   assert np.all(derivative.gradient_valid)
   valid_gradients+=int(np.sum(derivative.gradient_valid))
   assert np.all(value.value_converged)
   assert np.all(value.seed_support_proven[value.support_required])
   methods,ns=np.unique(value.diagnostics['finite_source_method'],return_counts=True)
   for method,n in zip(methods,ns):counts[str(method)]=counts.get(str(method),0)+int(n)
   total+=len(value.magnifications);converged+=int(np.sum(value.value_converged));seeds+=int(np.sum(value.seed_support_proven));certified+=int(np.sum(value.support_certified))
  routing.append({'orbit':orbit,'profile':profile,'n':total,'methods':counts,'value_converged':converged,'seed_support_proven':seeds,'support_certified':certified,'valid_gradient_entries':valid_gradients})
(e/'routing-counts.json').write_text(json.dumps(routing,indent=2)+'\n')
