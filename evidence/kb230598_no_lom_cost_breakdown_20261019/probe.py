import sys,os,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evidence/kb230598_no_lom_api_20261018'))
from common import *
from autodiff_vbm import limb_darkening_route
out=Path(__file__).resolve().parent
c=b.AutodiffVBM();c.SetObjectCoordinates(info['sky']['coordinates'])
@jax.jit
def geo(t):
 _,x,y=c.BinaryLightCurveParallax(jnp.asarray(vector),t,a1=None)
 return x,y
coeff={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025}
epochs=np.load(info['epochs_path']); rows=[]
def timing(fn,*args):
 b.block_tree(fn(*args)); samples=[]
 for _ in range(9):
  start=time.perf_counter_ns();b.block_tree(fn(*args));samples.append((time.perf_counter_ns()-start)/1e6)
 return float(np.median(samples))
for d in info['datasets']:
 t=jnp.asarray(epochs[d['name']]);x,y=geo(t);b.block_tree((x,y));ld=coeff[d['band']]
 lc=jax.jit(lambda x,y:lc_mag(x,y,separation,q,rho,limb_c=ld,absolute_tolerance=1e-3,relative_tolerance=1e-3,return_info=True))
 ad=jax.jit(lambda x,y:limb_darkening_route(x,y,rho,q,jnp.full_like(x,separation),ld,tol=1e-3,retol=1e-3))
 lr=lc(x,y);ar=ad(x,y);b.block_tree((lr,ar))
 lm=np.asarray(lr.support_required).astype(bool); am=np.asarray(ar[1])==1; union=lm|am
 row={'dataset':d['name'],'n':len(t),'lc_integral':int(lm.sum()),'ad_finite':int(am.sum()),'union':int(union.sum()),'geometry_ms':timing(geo,t),'lc_kernel_ms':timing(lc,x,y),'ad_kernel_ms':timing(ad,x,y)}
 if union.any():
  ux=jnp.asarray(np.asarray(x)[union]);uy=jnp.asarray(np.asarray(y)[union]);row.update(lc_union_ms=timing(lc,ux,uy),ad_union_ms=timing(ad,ux,uy))
 rows.append(row);print(json.dumps(row),flush=True);(out/'results.json').write_text(json.dumps(rows,indent=2)+'\n');jax.clear_caches()
