from pathlib import Path
import subprocess
root=Path.cwd();e=root/'evidence/algebraic_lom_profile_20261019'
exec(compile((root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
e=root/'evidence/algebraic_lom_profile_20261019'
paths=[root/'src/lcbinint/magnification/finite_source_magnifier.cpp',root/'tests/unit/test_core.cpp',Path(lc._native.__file__)]
hashes=lambda:{str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
before=hashes();rows=[];arrays={};baseline=np.load(e/'baseline-values.npz');old=np.load(root/'evidence/algebraic_lom_20261019/after-group-values.npz')
for orbit in ['static','kepler']:
 for profile in ['uniform','paper_ld']:
  groups={}
  for idx,d in enumerate(info['datasets']):
   ld=0. if profile=='uniform' else coeff[d['band']]
   groups.setdefault(ld,[]).append((epochs[d['name']],photo[d['name']+'__flux'],photo[d['name']+'__error'],np.full(len(epochs[d['name']]),idx,np.int32)))
  models=[model(ld,orbit=orbit) for ld in sorted(groups)]
  data=tuple(tuple(jnp.array(np.concatenate([row[i] for row in groups[ld]])) for i in range(4)) for ld in sorted(groups))
  native_times=[np.asarray(a[0]) for a in data]
  def call(gradient=False): return [c(t,p,with_gradient=gradient) for c,t in zip(models,native_times)]
  vals=call();grads=call(True);parity=[]
  for i,(v,g) in enumerate(zip(vals,grads)):
   key=f'{orbit}__{profile}__{i}';arrays[key+'__mu']=v.magnifications;arrays[key+'__gradient']=g.gradients
   if orbit=='kepler':
    a=old[f'{profile}__{i}__mu'];b=old[f'{profile}__{i}__gradient'];parity.append({'max_value_relative':float(np.max(abs(v.magnifications-a)/abs(a))),'max_gradient_scaled':float(np.max(abs(g.gradients-b)/np.maximum(abs(b),1e-8)))})
  names=tuple(p);vector=jnp.array([p[k] for k in names])
  def objective(vector,data):
   params=dict(zip(names,vector));A=jnp.concatenate([c(a[0],params).magnifications for c,a in zip(models,data)]); y=jnp.concatenate([a[1] for a in data]);err=jnp.concatenate([a[2] for a in data]);ids=jnp.concatenate([a[3] for a in data]);w=1/err**2
   segment=lambda x:jax.ops.segment_sum(x,ids,num_segments=18)
   wt=segment(w);abar=segment(w*A)/wt;ybar=segment(w*y)/wt;ac=A-abar[ids];yc=y-ybar[ids];fs=segment(w*ac*yc)/segment(w*ac*ac);fb=ybar-fs*abar
   return .5*jnp.sum(((y-fs[ids]*A-fb[ids])/err)**2)
  vg=jax.jit(jax.value_and_grad(objective));loss,g=block(vg(vector,data));assert np.isfinite(np.asarray(g)).all()
  row={'orbit':orbit,'profile':profile,'n':77843,'parameters':names,'native_value':timing(call),'native_full_jacobian':timing(lambda:call(True),3),'likelihood_reverse':timing(lambda:vg(vector,data)),'loss':float(loss),'gradient':np.asarray(g).tolist(),'parity':parity}
  rows.append(row);print(json.dumps(row),flush=True)
  (e/'measurement-progress.json').write_text(json.dumps(rows,indent=2));jax.clear_caches()
after=hashes();assert before==after
(e/'measurement.json').write_text(json.dumps({'rows':rows,'hashes':before,'unchanged':before==after,'affinity':sorted(os.sched_getaffinity(0)),'tolerance':1e-3,'float64':True,'compilation_excluded':True},indent=2))
np.savez_compressed(e/'measurement-values.npz',**arrays)
