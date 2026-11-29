from pathlib import Path
import os,sys,time,json,hashlib
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
os.environ.update(JAX_ENABLE_X64='true',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(HERE/'cache'),MPLCONFIGDIR=str(HERE/'mpl'))
os.sched_setaffinity(0,{0})
sys.meta_path=[f for f in sys.meta_path if '_editable' not in type(f).__module__]
sys.path.insert(0,str(HERE/'build'))
import numpy as np
import jax
import jax.numpy as jnp
import lcbinint as lc
from lcbinint_jax import binary_algebraic_boundary_batch_ffi as kernel
assert Path(lc.__file__).is_relative_to(HERE/'build')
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
