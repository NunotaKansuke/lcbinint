from pathlib import Path
import sys,os,json,hashlib,time
root=Path.cwd();e=root/'evidence/orbital_caustic_support_20261020';mode=sys.argv[1];tag=sys.argv[2] if len(sys.argv)>2 else mode
PACKAGE=e if mode=='baseline' else root/'build-point-selector'
setup=(root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0].replace("ROOT/'build-point-selector'","PACKAGE")
exec(compile(setup,'setup','exec'))
e=root/'evidence/orbital_caustic_support_20261020'
assert Path(lc.__file__).is_relative_to(PACKAGE)
if mode=='baseline':
 old=json.loads((root/'evidence/algebraic_lom_profile_20261019/measurement.json').read_text())
 assert hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest()==next(v for k,v in old['hashes'].items() if k.endswith('.so'))

def timed(f,n=7):
 block(f());wall=[];cpu=[]
 for _ in range(n):
  start=time.perf_counter();cs=time.process_time();block(f());cpu.append(time.process_time()-cs);wall.append(time.perf_counter()-start)
 return {'seconds':wall,'cpu_seconds':cpu,'median_seconds':float(np.median(wall)),'median_cpu_seconds':float(np.median(cpu))}
rows=[];arrays={}
for orbit in ['static','kepler']:
 for profile in ['uniform','paper_ld']:
  groups={}
  for idx,d in enumerate(info['datasets']):
   ld=0. if profile=='uniform' else coeff[d['band']]
   groups.setdefault(ld,[]).append((epochs[d['name']],photo[d['name']+'__flux'],photo[d['name']+'__error'],np.full(len(epochs[d['name']]),idx,np.int32)))
  models=[model(ld,orbit=orbit) for ld in sorted(groups)]
  data=tuple(tuple(jnp.array(np.concatenate([row[i] for row in groups[ld]])) for i in range(4)) for ld in sorted(groups));times=[np.asarray(a[0]) for a in data]
  def call(gradient=False):return [c(t,p,with_gradient=gradient) for c,t in zip(models,times)]
  vals=[c(t,p,with_diagnostics=True) for c,t in zip(models,times)];grads=call(True)
  for i,(v,g) in enumerate(zip(vals,grads)):
   key=f'{orbit}__{profile}__{i}';arrays[key+'__mu']=v.magnifications;arrays[key+'__gradient']=g.gradients;arrays[key+'__gradient_valid']=g.gradient_valid
  names=tuple(p);vector=jnp.array([p[k] for k in names])
  def objective(vector,data):
   params=dict(zip(names,vector));A=jnp.concatenate([c(a[0],params).magnifications for c,a in zip(models,data)]);y=jnp.concatenate([a[1] for a in data]);err=jnp.concatenate([a[2] for a in data]);ids=jnp.concatenate([a[3] for a in data]);w=1/err**2
   segment=lambda x:jax.ops.segment_sum(x,ids,num_segments=18)
   wt=segment(w);abar=segment(w*A)/wt;ybar=segment(w*y)/wt;ac=A-abar[ids];yc=y-ybar[ids];fs=segment(w*ac*yc)/segment(w*ac*ac);fb=ybar-fs*abar
   return .5*jnp.sum(((y-fs[ids]*A-fb[ids])/err)**2)
  vg=jax.jit(jax.value_and_grad(objective));loss,g=block(vg(vector,data));assert np.isfinite(np.asarray(g)).all()
  row={'orbit':orbit,'profile':profile,'n':77843,'integrated':sum(int(np.sum(v.support_required)) for v in vals),'value':timed(call),'full_jacobian':timed(lambda:call(True),3),'likelihood_reverse':timed(lambda:vg(vector,data)),'loss':float(loss),'gradient':np.asarray(g).tolist()}
  # Different proposals must pay for q-dependent geometry afresh.
  proposals=[block(vector.at[names.index('q')].multiply(1.+1e-4*k)) for k in range(1,8)];counter=[0]
  def proposal():
   k=counter[0]%len(proposals);counter[0]+=1;return vg(proposals[k],data)
  if orbit=='kepler':row['changing_q_reverse']=timed(proposal)
  rows.append(row);print(json.dumps(row),flush=True);(e/(tag+'-progress.json')).write_text(json.dumps(rows,indent=2));jax.clear_caches()
np.savez_compressed(e/(tag+'-values.npz'),**arrays)
(e/(tag+'.json')).write_text(json.dumps({'mode':mode,'tag':tag,'rows':rows,'native_sha256':hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest(),'affinity':sorted(os.sched_getaffinity(0)),'jax':jax.__version__,'numpy':np.__version__},indent=2))
