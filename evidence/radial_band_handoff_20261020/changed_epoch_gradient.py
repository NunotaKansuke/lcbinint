from pathlib import Path
exec(compile(Path('evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0], 'benchmark_setup', 'exec'))
# Actual epochs with a scalar likelihood; check orbit/parallax chain directions
# independently of transposing the custom JVP.
all_t=np.concatenate([epochs[d['name']] for d in info['datasets']]);before=np.load(ROOT/'evidence/radial_band_handoff_20261020/baseline-phase2-values.npz');after=np.load(ROOT/'evidence/radial_band_handoff_20261020/candidate-phase2-values.npz');changed=np.any(before['kepler__uniform__0__jacobian']!=after['kepler__uniform__0__jacobian'],axis=1);idx=np.flatnonzero(changed);extra=json.loads((ROOT/'evidence/radial_band_handoff_20261020/gradient-epoch-coverage.json').read_text())['additional'];t=jnp.asarray(np.unique(np.concatenate((all_t[idx],extra))));names=tuple(p);v=jnp.asarray([p[k] for k in names]);rows=[]
assert len(idx)>0
scale=jnp.asarray([{'t0':.01,'u0':.001,'tE':.03,'alpha':.002,'rho':1e-6,'q':1e-5,'s':.001,'piEN':.001,'piEE':.001,'g1':1e-6,'g2':1e-6,'g3':1e-6,'lom_szs':.001,'lom_ar':.001}[k] for k in names]);rng=np.random.default_rng(783)
for ld in [0.,.5281,.614175,.70025]:
 c=model(ld,tol=1e-3); tight=model(ld,tol=1e-9)
 exact=jnp.asarray(tight(np.asarray(t),p).magnifications);sigma=jnp.maximum(1.,exact)*.01;target=exact+sigma
 def loss(v,curve):
  A=curve(t,dict(zip(names,v))).magnifications
  return .5*jnp.sum(((A-target)/sigma)**2)
 f=jax.jit(lambda vv:loss(vv,tight));vg=jax.jit(jax.value_and_grad(lambda vv:loss(vv,c)));value,g=block(vg(v));assert np.isfinite(np.asarray(g)).all()
 for direction in range(3):
  d=rng.normal(size=len(names));d=d/np.linalg.norm(d);d=jnp.asarray(d)*scale;ad=float(jnp.dot(g,d));steps=[]
  for h in [1e-2,3e-3,1e-3]:
   fd=float((f(v+h*d)-f(v-h*d))/(2*h)); rel=abs(fd-ad)/max(abs(fd),abs(ad),1e-8);steps.append({'step':h,'finite_difference':fd,'relative_error':rel})
  row={'ld':ld,'direction':direction,'analytic':ad,'steps':steps};rows.append(row);print(row,flush=True)
  assert min(x['relative_error'] for x in steps) < 2e-3, row
(ROOT/'evidence/radial_band_handoff_20261020/changed-epoch-gradient.json').write_text(json.dumps({'passed':True,'n':len(t),'rows':rows,'gradient_tolerance':1e-3,'finite_difference_tolerance':1e-9,'scope':'synthetic Gaussian scalar objective at union of all epochs with changed Jacobians across LD groups; all 14 physical parameters','names':names},indent=2)+'\n')
