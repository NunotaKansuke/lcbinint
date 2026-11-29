from pathlib import Path
import os,sys,json,importlib.util,time
os.environ['PYTHONDONTWRITEBYTECODE']='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['XDG_CACHE_HOME']=str(HERE/'cache');os.environ['MPLCONFIGDIR']=str(HERE/'mpl')
s=importlib.util.spec_from_file_location('bench',ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py');b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
np,jnp,jax=b.np,b.jnp,b.jax
from lcbinint_jax.cpp_backend import binary_algebraic_boundary_batch_ffi as lc_mag
from autodiff_vbm import binary_mag_from_trajectory as ad_mag,binary_mag_limb_darkening_from_trajectory as ad_ld
from microlux import binary_mag_from_trajectory as lux_mag
info=json.loads((HERE/'inputs.json').read_text());v=np.array(info['vbm_vector']);p=info['params'];q=p['q'];rho=p['rho']
epochs=np.load(HERE/'epochs.npz');alltimes=np.sort(np.concatenate([epochs[k] for k in epochs.files]));near=alltimes[abs(alltimes-p['t0'])<10];times=np.unique(np.r_[alltimes[np.linspace(0,len(alltimes)-1,12,dtype=int)],near[np.linspace(0,len(near)-1,20,dtype=int)]])
c=b.VBM();c.SetObjectCoordinates(info['sky']['coordinates']);c.Tol=c.RelTol=1e-3;c.a1=0.;c.a2=0.;out=c.BinaryLightCurveKepler(v.tolist(),times);ref=np.asarray(out[0]);x,y,sep=(np.asarray(a) for a in out[1:]);xyz=jnp.asarray(np.column_stack([x,y,sep]));t=jnp.asarray(times)
ad=b.AutodiffVBM();ad.SetObjectCoordinates(info['sky']['coordinates']);ad.Tol=ad.RelTol=1e-3
r=ad.BinaryLightCurveKepler(jnp.asarray(v),t);b.block_tree(r)
geometry_error={k:float(np.max(abs(np.asarray(a)-z))) for k,a,z in zip(['x','y','s'],r[1:],[x,y,sep])};print('geometry error',geometry_error,flush=True)
np.savez_compressed(HERE/'gate_inputs.npz',times=times,x=x,y=y,separation=sep,vbm=ref)
rows=[]
for ld in [0.,.5281]:
 c.a1=ld;native_args=list(zip(sep.tolist(),x.tolist(),y.tolist()))
 calls={'vbm_geometry':lambda:np.array([c.BinaryMag2(ss,q,xx,yy,rho) for ss,xx,yy in native_args]),'lcbinint':jax.jit(lambda a:jax.lax.map(lambda z:lc_mag(z[:1],z[1:2],z[2],q,rho,limb_c=ld,absolute_tolerance=1e-3,relative_tolerance=1e-3)[0],a)),'microjax':jax.jit(lambda a:jax.lax.map(lambda z:b.microjax_mag_binary(jnp.reshape(z[0]+1j*z[1],(1,)),rho,s=z[2],q=q,u1=ld,backend='cpu')[0],a)),'microlux':jax.jit(lambda a:lux_mag(a[:,0]+1j*a[:,1],rho,q,a[:,2],tol=1e-3,retol=1e-3,limb_darkening_coeff=ld or None)),'autodiff_vbm':jax.jit(lambda a:ad_mag(a[:,0],a[:,1],rho,q,a[:,2],tol=1e-3,retol=1e-3) if ld==0 else ad_ld(a[:,0],a[:,1],rho,q,a[:,2],a1=ld,tol=1e-3,retol=1e-3))}
 for lib,fn in calls.items():
  def invoke():return fn() if lib=='vbm_geometry' else fn(xyz)
  start=time.monotonic();a=invoke()
  if lib!='vbm_geometry':b.block_tree(a)
  first=time.monotonic()-start;start=time.monotonic();a=invoke()
  if lib!='vbm_geometry':b.block_tree(a)
  elapsed=time.monotonic()-start;a=np.asarray(a);row={'library':lib,'ld':ld,'n':len(a),'finite':int(np.isfinite(a).sum()),'first_seconds':first,'steady_seconds':elapsed,'values':a.tolist()};rows.append(row);(HERE/'gate.json').write_text(json.dumps({'geometry_error':geometry_error,'rows':rows},indent=2)+'\n');print(lib,ld,'first',first,'steady',elapsed,'finite',np.isfinite(a).sum(),flush=True)
