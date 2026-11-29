from pathlib import Path
exec(compile(Path('evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0], 'benchmark_setup', 'exec'))
# Actual epochs with a scalar likelihood; check orbit/parallax chain directions
# independently of transposing the custom JVP.
t=np.asarray(epochs['KMTC02_V']);idx=np.unique(np.linspace(0,len(t)-1,16,dtype=int));t=jnp.asarray(t[idx]); y=jnp.asarray(photo['KMTC02_V__flux'][idx]); error=jnp.asarray(photo['KMTC02_V__error'][idx]); names=tuple(p);v=jnp.asarray([p[k] for k in names]); rows=[]
scale=jnp.asarray([{'t0':.01,'u0':.001,'tE':.03,'alpha':.002,'rho':1e-6,'q':1e-5,'s':.001,'piEN':.001,'piEE':.001,'g1':1e-6,'g2':1e-6,'g3':1e-6,'lom_szs':.001,'lom_ar':.001}[k] for k in names]);rng=np.random.default_rng(783)
for ld in [0.,.70025]:
 c=model(ld,tol=1e-7)
 def loss(v):
  A=c(t,dict(zip(names,v))).magnifications; w=1/error**2;abar=jnp.sum(w*A)/jnp.sum(w);ybar=jnp.sum(w*y)/jnp.sum(w);ac=A-abar;yc=y-ybar;fs=jnp.sum(w*ac*yc)/jnp.sum(w*ac**2);fb=ybar-fs*abar
  return .5*jnp.sum(((y-fs*A-fb)/error)**2)
 f=jax.jit(loss);vg=jax.jit(jax.value_and_grad(loss));value,g=block(vg(v));assert np.isfinite(np.asarray(g)).all()
 for direction in range(3):
  d=rng.normal(size=len(names));d=d/np.linalg.norm(d);d=jnp.asarray(d)*scale;ad=float(jnp.dot(g,d));steps=[]
  for h in [1e-2,3e-3,1e-3]:
   fd=float((f(v+h*d)-f(v-h*d))/(2*h)); rel=abs(fd-ad)/max(abs(fd),abs(ad),1e-8);steps.append({'step':h,'finite_difference':fd,'relative_error':rel})
  row={'ld':ld,'direction':direction,'analytic':ad,'steps':steps};rows.append(row);print(row,flush=True)
  assert min(x['relative_error'] for x in steps) < 2e-3, row
(ROOT/'evidence/orbital_cost_reduction_20261020/gradient-gate.json').write_text(json.dumps({'passed':True,'n':len(t),'rows':rows,'tolerance':1e-7,'names':names},indent=2)+'\n')
