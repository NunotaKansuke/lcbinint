from pathlib import Path
import os,sys,json,types,time
os.environ['PYTHONDONTWRITEBYTECODE']='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['XDG_CACHE_HOME']=str(HERE/'cache');os.environ['MPLCONFIGDIR']=str(HERE/'mpl')
src=ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py';code=src.read_text().replace('build-route-unified/lcbinint','build-point-selector/lcbinint')
b=types.ModuleType('bench');b.__file__=str(src);exec(compile(code,str(src),'exec'),b.__dict__)
np,jax,jnp=b.np,b.jax,b.jnp
info=json.loads((HERE/'inputs.json').read_text());p=info['params'];vector=b.parameter_vector(p);coeff={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025}
assert b.digest(b.lcbinint_native.__file__)==info['lcbinint_native_sha256']
def make_call(lib,ld):
 if lib=='lcbinint':
  c=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-3,finite_source_reltol=1e-3),limb_darkening=b.LimbDarkening.linear(ld))
  assert c.options.finite_source_backend=='algebraic_boundary'
  return lambda t:c(t,p)
 if lib=='vbm':
  c=b.VBM();c.Tol=c.RelTol=1e-3;c.a1=ld;c.a2=0.
  return lambda t:c.BinaryLightCurve(vector.tolist(),t)
 if lib=='autodiff_vbm':
  c=b.AutodiffVBM();c.Tol=c.RelTol=1e-3
  return jax.jit(lambda t:c.BinaryLightCurve(jnp.asarray(vector),t,a1=ld or None)[0])
 v=vector.copy();v[3]+=np.pi;v=jnp.asarray(v)
 if lib=='microlux':
  return jax.jit(lambda t:b.microlux_model.binary_mag(v[6],v[2],jnp.exp(v[5]),jnp.exp(v[4]),jnp.exp(v[1]),jnp.exp(v[0]),v[3]*180/jnp.pi,t,tol=1e-3,retol=1e-3,limb_darkening_coeff=ld or None))
 if lib=='microjax':
  def f(t):
   tau=(t-v[6])*jnp.exp(-v[5]);w=-v[2]*jnp.sin(v[3])+tau*jnp.cos(v[3])+1j*(v[2]*jnp.cos(v[3])+tau*jnp.sin(v[3]))
   return b.microjax_mag_binary(w,jnp.exp(v[4]),s=jnp.exp(v[0]),q=jnp.exp(v[1]),u1=ld,backend='cpu')
  return jax.jit(f)
 raise ValueError(lib)
def decode(lib,r):return np.asarray(r.magnifications if lib=='lcbinint' else r[0] if lib=='vbm' else r)
