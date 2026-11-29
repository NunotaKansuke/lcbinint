from pathlib import Path
R=Path.cwd();E=R/'evidence/epoch_reuse_20261020'
s=(E/'adaptive_curve_probe.py').read_text().split('rows=[];snap={}')[0];s=s.replace('   pending=following',"   print('ADAPT',len(cache),len(following),flush=True)\n   pending=following");exec(compile(s,'adaptive_curve_definitions','exec'))
from statistics import median
class PreparedCurve:
 def __init__(self,adaptive):
  self.curve=adaptive.curve;self.t=adaptive.t;self.inverse=adaptive.inverse;self.indices=adaptive.plan_indices;lookup={int(i):k for k,i in enumerate(self.indices)};self.blocks=[]
  for lo,hi,nodes in adaptive.leaves:
   if hi-lo<=17:self.blocks.append((lo,hi,np.array([lookup[i] for i in range(lo,hi)]),None,None,None));continue
   checks=np.unique(np.rint(np.linspace(lo,hi-1,17)).astype(int))[1::2];self.blocks.append((lo,hi,np.array([lookup[int(i)] for i in nodes]),adaptive.basis(np.arange(lo,hi),nodes),np.array([lookup[int(i)] for i in checks]),adaptive.basis(checks,nodes)))
 def evaluate(self,params):
  out=self.curve(self.t[self.indices],params,with_gradient=True);assert np.all(out.gradient_valid);values=np.column_stack((out.magnifications,out.gradients));result=np.empty((len(self.t),15));error=np.zeros(2)
  for lo,hi,nodes,basis,checks,checkbasis in self.blocks:
   if basis is None:result[lo:hi]=values[nodes];continue
   result[lo:hi]=basis@values[nodes];expected=values[checks];delta=abs(checkbasis@values[nodes]-expected)/np.maximum(abs(expected),1);error=np.maximum(error,[delta[:,0].max(),delta[:,1:].max()])
  assert np.isfinite(result).all()
  return result[self.inverse],{'sampled_epochs':len(self.indices),'native_calls':1,'sampled_value_error':float(error[0]),'sampled_jacobian_error':float(error[1]),'sampled_validation_passed':bool(error[0]<1e-7 and error[1]<1e-5)}
rows=[]
reference0=json.loads((E/'baseline-likelihood.json').read_text());variants=json.loads((E/'qvariant-gate.json').read_text())['rows']
for profile in ['uniform','paper_ld']:
 groups={}
 for idx,d in enumerate(info['datasets']):
  ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append((epochs[d['name']],photo[d['name']+'__flux'],photo[d['name']+'__error'],np.full(len(epochs[d['name']]),idx,np.int32)))
 prepared=[];data=[]
 for ld,items in sorted(groups.items()):
  d=tuple(np.concatenate([a[k] for a in items]) for k in range(4));adaptive=AdaptiveCurve(model(ld,tol=1e-9),d[0]);adaptive.evaluate(p);prepared.append(PreparedCurve(adaptive));data.append(d)
 y=np.concatenate([d[1] for d in data]);err=np.concatenate([d[2] for d in data]);ids=np.concatenate([d[3] for d in data])
 cases=[('nominal',p,reference0['kepler__'+profile]['value'],np.asarray(reference0['kepler__'+profile]['gradient']))]
 for variant in [1,7]:
  ref=next(r for r in variants if r['orbit']=='kepler' and r['profile']==profile and r['variant']==variant);params=dict(p);params['q']=ref['q'];cases.append(('q'+str(variant),params,ref['value'],np.asarray(ref['gradient'])))
 for case,params,refLoss,refGrad in cases:
  start=time.perf_counter();[c.evaluate(params) for c in prepared];first=time.perf_counter()-start
  for rep in range(3):
   start=time.perf_counter();outputs=[c.evaluate(params) for c in prepared];a=np.concatenate([o[0][:,0] for o in outputs]);j=np.concatenate([o[0][:,1:] for o in outputs]);loss,g=objective(a,j,y,err,ids);seconds=time.perf_counter()-start;assert np.isfinite(loss) and np.isfinite(g).all()
   delta=float(loss-refLoss);gradient_error=float(np.max(abs(g-refGrad)/np.maximum(abs(refGrad),1)));checks=all(o[1]['sampled_validation_passed'] for o in outputs)
   row={'profile':profile,'case':case,'rep':rep,'seconds':seconds,'first_compile_included_seconds':first,'stats':[o[1] for o in outputs],'loss_delta':delta,'gradient_scaled_difference':gradient_error,'sampled_validation_passed':checks,'global_comparison_passed':bool(abs(delta)<.1 and gradient_error<2e-3),'production_adoption':False};rows.append(row);print(row,flush=True)
  (E/'tight-prepared-curve-probe-progress.json').write_text(json.dumps(rows,indent=2)+'\n')
(E/'tight-prepared-curve-probe.json').write_text(json.dumps({'production_adoption':False,'certified_time_interval_error':False,'scope':'reuses nominal online-adaptive mesh and fixed interpolation weights; one normal API call per LD group; all sample validation and global errors retained, including rejected cases; no HMC or parameter-region certification','rows':rows},indent=2)+'\n')
