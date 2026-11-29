from pathlib import Path
import os,sys,time,json,hashlib
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
os.environ.update(JAX_ENABLE_X64='true',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(HERE/'cache'),MPLCONFIGDIR=str(HERE/'mpl'))
os.sched_setaffinity(0,{0})
sys.meta_path=[f for f in sys.meta_path if '_editable' not in type(f).__module__]
sys.path.insert(0,str(ROOT/'build-point-selector'))
import numpy as np
import jax
import jax.numpy as jnp
import lcbinint as lc
from lcbinint_jax import binary_algebraic_boundary_batch_ffi as kernel
assert Path(lc.__file__).is_relative_to(ROOT/'build-point-selector')
info=json.loads((ROOT/'evidence/kb230598_api_comparison_20261018/inputs.json').read_text())
raw=info['params']; p={k:raw[k] for k in ('t0','u0','tE','alpha','rho','q','s','piEN','piEE','g1','g2','g3')};p.update(lom_szs=raw['r_s'],lom_ar=raw['a_s'])
epochs=np.load(ROOT/'evidence/kb230598_api_comparison_20261018/epochs.npz'); photo=np.load(ROOT/'evidence/kb230598_hmc_gradient_20261019/photometry.npz')
coeff={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025}
def model(ld,orbit='kepler',tol=1e-3):
 return lc.LightCurve(orbital_motion=orbit,parallax=True,t_ref=p['t0'],sky=lc.obs.SkyCoord(info['sky']['ra_deg'],info['sky']['dec_deg']),options=lc.Options(coordinates='vbm',tol=tol,reltol=tol),limb_darkening=lc.LimbDarkening.linear(ld))
def block(v):
 for a in jax.tree_util.tree_leaves(v):
  if hasattr(a,'block_until_ready'):a.block_until_ready()
 return v
def timing(f,n=7):
 block(f()); times=[]
 for _ in range(n):
  start=time.perf_counter();block(f());times.append(time.perf_counter()-start)
 return {'seconds':times,'median_seconds':float(np.median(times))}
rows=[];profiles=[]
for profile in ('uniform','paper_ld'):
 groups={}
 for idx,d in enumerate(info['datasets']):
  ld=0. if profile=='uniform' else coeff[d['band']]; c=model(ld);t=epochs[d['name']]
  result=c(t,p,with_diagnostics=True); f=c(t,p,with_gradient=True)
  np.testing.assert_allclose(result.magnifications,f.magnifications,rtol=2e-3,atol=2e-3)
  assert np.isfinite(f.gradients).all()
  row={'dataset':d['name'],'profile':profile,'n':len(t),'integrated':int(np.sum(result.support_required)),'values_converged':int(np.sum(result.value_converged)),'gradient_valid':int(np.sum(f.gradient_valid)),'coverage_certified':int(np.sum(result.support_certified)),'gradient_parameters':f.gradient_parameters,'native_value':timing(lambda:c(t,p)), 'native_full_jacobian':timing(lambda:c(t,p,with_gradient=True),3)}
  rows.append(row); print(profile,d['name'],row['native_value']['median_seconds'],row['native_full_jacobian']['median_seconds'],flush=True)
  groups.setdefault(ld,[]).append((t,photo[d['name']+'__flux'],photo[d['name']+'__error'],np.full(len(t),idx,np.int32)))
  (HERE/'timing-progress.json').write_text(json.dumps(rows,indent=2))
 names=tuple(p);v=jnp.array([p[k] for k in names]);data=[];models=[]
 for ld,items in sorted(groups.items()):
  data.append(tuple(jnp.array(np.concatenate([row[i] for row in items])) for i in range(4)));models.append(model(ld))
 data=tuple(data)
 def objective(vector,data):
  params=dict(zip(names,vector)); mags=[c(a[0],params).magnifications for c,a in zip(models,data)]
  A=jnp.concatenate(mags); y=jnp.concatenate([a[1] for a in data]); e=jnp.concatenate([a[2] for a in data]); ids=jnp.concatenate([a[3] for a in data]);w=1/e**2
  segment=lambda x:jax.ops.segment_sum(x,ids,num_segments=18)
  wt=segment(w); abar=segment(w*A)/wt; ybar=segment(w*y)/wt; ac=A-abar[ids];yc=y-ybar[ids]
  fs=segment(w*ac*yc)/segment(w*ac*ac);fb=ybar-fs*abar
  return .5*jnp.sum(((y-fs[ids]*A-fb[ids])/e)**2)
 value=jax.jit(objective); grad=jax.jit(jax.value_and_grad(objective)); start=time.perf_counter();loss,g=block(grad(v,data));first=time.perf_counter()-start
 assert np.isfinite(np.asarray(g)).all()
 row={'profile':profile,'n':77843,'names':names,'loss':float(loss),'gradient':np.asarray(g).tolist(),'first_value_gradient_seconds':first,'jax_value':timing(lambda:value(v,data)),'jax_reverse_value_gradient':timing(lambda:grad(v,data))}
 profiles.append(row);print('HMC',profile,row['jax_reverse_value_gradient']['median_seconds'],flush=True)
 jax.clear_caches()
# Compare vector-s and the previous per-epoch ABI pattern on identical geometry.
c=model(.5281); t=np.asarray(epochs['KMTC02_V']); geo=c.finite_source_geometry(t,p); x=jnp.array(geo.source_x);y=jnp.array(geo.source_y);s=jnp.array(geo.separation);q=float(np.asarray(geo.mass_ratio)[0]);rho=p['rho']
args=jnp.stack((x,y,s),axis=1)
vector=jax.jit(lambda a:kernel(a[:,0],a[:,1],a[:,2],q,rho,limb_c=.5281,absolute_tolerance=1e-3,relative_tolerance=1e-3))
single=jax.jit(lambda a:jax.lax.map(lambda z:kernel(z[:1],z[1:2],z[2],q,rho,limb_c=.5281,absolute_tolerance=1e-3,relative_tolerance=1e-3)[0],a))
a,b=block(vector(args)),block(single(args));np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)
abi={'n':len(t),'vector':timing(lambda:vector(args)),'per_epoch':timing(lambda:single(args)),'max_relative_difference':float(np.max(np.abs(np.asarray(a)-np.asarray(b))/np.abs(np.asarray(a))))}
abi['speed_ratio']=abi['per_epoch']['median_seconds']/abi['vector']['median_seconds']
result={'rows':rows,'joint_likelihood':profiles,'vector_separation':abi,'params':p,'reference_time':p['t0'],'head':(HERE/'baseline-head.txt').read_text().strip(),'native_sha256':hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest(),'affinity':sorted(os.sched_getaffinity(0)),'tolerances':[1e-3,1e-3],'warmup_excluded':True,'float64':True}
(HERE/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE',abi,flush=True)
