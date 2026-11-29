from pathlib import Path
import os,sys,json,importlib.util,time
os.environ['PYTHONDONTWRITEBYTECODE']='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['XDG_CACHE_HOME']=str(HERE/'cache');os.environ['MPLCONFIGDIR']=str(HERE/'mpl')
s=importlib.util.spec_from_file_location('bench',ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py');b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
np,jax,jnp=b.np,b.jax,b.jnp
from lcbinint_jax.cpp_backend import binary_algebraic_boundary_batch_ffi as lc_mag
from microlux import binary_mag_from_trajectory as lux_mag
info=json.loads((HERE/'inputs.json').read_text());p=info['params'];vector=info['vbm_vector'];q=p['q'];rho=p['rho'];separation=p['s']

def make_call(lib,ld):
 if lib=='vbm':
  c=b.VBM();c.SetObjectCoordinates(info['sky']['coordinates']);c.Tol=c.RelTol=1e-3;c.a1=ld;c.a2=0.
  return lambda t:c.BinaryLightCurveParallax(vector,t)
 c=b.AutodiffVBM();c.SetObjectCoordinates(info['sky']['coordinates']);c.Tol=c.RelTol=1e-3
 if lib=='autodiff_vbm':return jax.jit(lambda t:c.BinaryLightCurveParallax(jnp.asarray(vector),t,a1=ld or None)[0])
 # Reuse the public parallax trajectory. Its unused magnification output is
 # eliminated by JAX; gate.py verifies the optimized HLO has no VBM FFI call.
 def evaluate(t):
  _,x,y=c.BinaryLightCurveParallax(jnp.asarray(vector),t,a1=None)
  if lib=='lcbinint':return lc_mag(x,y,separation,q,rho,limb_c=ld,absolute_tolerance=1e-3,relative_tolerance=1e-3)
  if lib=='microjax':return b.microjax_mag_binary(x+1j*y,rho,s=separation,q=q,u1=ld,backend='cpu')
  if lib=='microlux':return lux_mag(x+1j*y,rho,q,separation,tol=1e-3,retol=1e-3,limb_darkening_coeff=ld or None)
  raise ValueError(lib)
 return jax.jit(evaluate)
