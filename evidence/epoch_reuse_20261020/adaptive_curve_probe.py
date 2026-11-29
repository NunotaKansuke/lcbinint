from pathlib import Path
R=Path.cwd();E=R/'evidence/epoch_reuse_20261020'
exec(compile((R/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
# Experimental: sampled error estimates, not a certified time-interval bound.
class AdaptiveCurve:
 def __init__(self,curve,times,tile=256):
  self.curve=curve;self.t,self.inverse=np.unique(times,return_inverse=True);self.tile=tile
 def basis(self,indices,nodes):
  a,b=self.t[nodes[0]],self.t[nodes[-1]];xn=2*(self.t[nodes]-a)/(b-a)-1;x=2*(self.t[indices]-a)/(b-a)-1
  d=xn[:,None]-xn[None,:];np.fill_diagonal(d,1);w=1/np.prod(d,axis=1);delta=x[:,None]-xn;hit=delta==0
  with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
   z=w/np.where(hit,1,delta);z/=z.sum(axis=1)[:,None]
  k=np.flatnonzero(hit.any(axis=1));z[k]=hit[k]
  return z
 def evaluate(self,params):
  cache={};pending=[(0,len(self.t))];leaves=[];physical=0;calls=0
  while pending:
   proposals=[];requested=set()
   for lo,hi in pending:
    if hi-lo<=17:nodes=np.arange(lo,hi);checks=nodes
    else:
     indices=np.unique(np.rint(np.linspace(lo,hi-1,17)).astype(int));nodes=indices[::2];checks=indices[1::2]
    proposals.append((lo,hi,nodes,checks));requested.update(nodes.tolist());requested.update(checks.tolist())
   todo=np.asarray(sorted(requested-cache.keys()),dtype=int)
   for start in range(0,len(todo),self.tile):
    take=todo[start:start+self.tile];ts=np.full(self.tile,self.t[-1]);ts[:len(take)]=self.t[take]
    out=self.curve(ts,params,with_gradient=True)
    assert np.isfinite(out.magnifications).all() and np.isfinite(out.gradients).all()
    assert np.all(out.gradient_valid)
    values=np.column_stack((out.magnifications,out.gradients))[:len(take)]
    cache.update(zip(take.tolist(),values));physical+=self.tile;calls+=1
   following=[]
   for lo,hi,nodes,checks in proposals:
    if hi-lo<=17:leaves.append((lo,hi,nodes));continue
    basis=self.basis(checks,nodes);expected=np.stack([cache[int(i)] for i in checks]);estimate=basis@np.stack([cache[int(i)] for i in nodes]);err=abs(estimate-expected)/np.maximum(abs(expected),1)
    stable=np.isfinite(basis).all() and np.max(np.sum(abs(basis),axis=1))<1e8
    if stable and np.max(err[:,0])<1e-7 and np.max(err[:,1:])<1e-5:leaves.append((lo,hi,nodes))
    else:mid=(lo+hi)//2;following.extend([(lo,mid),(mid,hi)])
   pending=following
  result=np.empty((len(self.t),15))
  for lo,hi,nodes in leaves:
   if hi-lo<=17:result[lo:hi]=np.stack([cache[i] for i in range(lo,hi)])
   else:result[lo:hi]=self.basis(np.arange(lo,hi),nodes)@np.stack([cache[int(i)] for i in nodes])
  assert np.isfinite(result).all()
  self.leaves=leaves;self.plan_indices=np.asarray(sorted(cache),dtype=int)
  return result[self.inverse],{'sampled_unique_epochs':len(cache),'physical_padded_epochs':physical,'native_calls':calls,'blocks':len(leaves)}
def objective(A,J,y,err,ids):
 w=1/err**2;seg=lambda x:np.bincount(ids,weights=x,minlength=18);wt=seg(w);ab=seg(w*A)/wt;yb=seg(w*y)/wt;ac=A-ab[ids];yc=y-yb[ids];fs=seg(w*ac*yc)/seg(w*ac*ac);fb=yb-fs*ab;r=y-fs[ids]*A-fb[ids]
 # Envelope theorem: fitted source/blend flux derivatives cancel.
 loss=.5*np.sum((r/err)**2);gradient=((-r*w*fs[ids])[:,None]*J).sum(axis=0)
 return loss,gradient
rows=[];snap={}
for profile in ['uniform','paper_ld']:
 groups={}
 for idx,d in enumerate(info['datasets']):
  ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append((epochs[d['name']],photo[d['name']+'__flux'],photo[d['name']+'__error'],np.full(len(epochs[d['name']]),idx,np.int32)))
 models=[];curves=[];all_data=[]
 for ld,items in sorted(groups.items()):
  d=tuple(np.concatenate([r[k] for r in items]) for k in range(4));c=model(ld);models.append(c);curves.append(AdaptiveCurve(c,d[0]));all_data.append(d)
 y=np.concatenate([d[1] for d in all_data]);err=np.concatenate([d[2] for d in all_data]);ids=np.concatenate([d[3] for d in all_data]);baseline=np.load(E/'baseline-phase2-values.npz');denseA=np.concatenate([baseline[f'kepler__{profile}__{i}__gradient_mu'] for i in range(len(curves))]);denseJ=np.concatenate([baseline[f'kepler__{profile}__{i}__jacobian'] for i in range(len(curves))]);denseLoss,denseG=objective(denseA,denseJ,y,err,ids);jax_reference=json.loads((E/'baseline-likelihood.json').read_text())['kepler__'+profile]
 start=time.perf_counter();first=[c.evaluate(p) for c in curves];first_seconds=time.perf_counter()-start
 for rep in range(3):
  start=time.perf_counter();outputs=[c.evaluate(p) for c in curves];a=np.concatenate([x[0][:,0] for x in outputs]);j=np.concatenate([x[0][:,1:] for x in outputs]);loss,g=objective(a,j,y,err,ids);seconds=time.perf_counter()-start
  assert np.isfinite(loss) and np.isfinite(g).all()
  row={'profile':profile,'rep':rep,'seconds':seconds,'first_seconds_compile_included':first_seconds,'stats':[x[1] for x in outputs],'loss':float(loss),'loss_delta':float(loss-denseLoss),'max_value_scaled_difference':float(np.max(abs(a-denseA)/np.maximum(abs(denseA),1))),'max_jacobian_scaled_difference':float(np.max(abs(j-denseJ)/np.maximum(abs(denseJ),1))),'max_objective_gradient_scaled_difference':float(np.max(abs(g-denseG)/np.maximum(abs(denseG),1))),'nominal_comparison_passed':bool(abs(loss-denseLoss)<.1 and np.max(abs(a-denseA)/np.maximum(abs(denseA),1))<1e-3 and np.max(abs(g-denseG)/np.maximum(abs(denseG),1))<2e-3),'dense_numpy_loss':float(denseLoss),'dense_numpy_gradient':denseG.tolist(),'dense_numpy_vs_jax_loss_delta':float(denseLoss-jax_reference['value']),'dense_numpy_vs_jax_gradient_scaled_difference':float(np.max(abs(denseG-np.asarray(jax_reference['gradient']))/np.maximum(abs(np.asarray(jax_reference['gradient'])),1))),'gradient':g.tolist()};rows.append(row);print(row,flush=True)
 (E/'adaptive-curve-probe-progress.json').write_text(json.dumps(rows,indent=2))
(E/'adaptive-curve-probe.json').write_text(json.dumps({'production_adoption':False,'certified_time_interval_error':False,'scope':'online sampled-error adaptive degree-8 time interpolation using ordinary LightCurve values+14 Jacobians; scalar profiled likelihood and envelope gradient; nominal parameter vector only','rows':rows},indent=2)+'\n')
