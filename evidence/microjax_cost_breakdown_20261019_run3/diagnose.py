from pathlib import Path
import sys,os,json,time,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OLD=ROOT/'evidence/kb230598_hmc_gradient_20261019';sys.path.insert(0,str(OLD))
from common import *
HERE=Path(__file__).resolve().parent;os.environ['XDG_CACHE_HOME']=str(HERE/'cache')
from microjax.inverse_ray.lightcurve import _binary_prefilter
from microjax.inverse_ray.cpu.lightcurve import mag_binary_cpu_one_shot_hybrid_lightcurve,_CPU_MULTIPOLE_GATE
from microjax.inverse_ray.geometry.lens import binary_geometry
from microjax.point_source import _images_point_source
v=jnp.asarray(vector);rows=[]
def save():
 (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
def timed(fn,*args):
 start=time.perf_counter();r=fn(*args);b.block_tree(r);first=time.perf_counter()-start;samples=[]
 for _ in range(5):
  start=time.perf_counter();r=fn(*args);b.block_tree(r);samples.append(time.perf_counter()-start)
 print('TIMED median',float(np.median(samples)),flush=True)
 with (HERE/'timing_samples.jsonl').open('a') as f:f.write(json.dumps({'first_seconds':first,'samples':samples})+'\n')
 return r,{'first_seconds':first,'samples_seconds':samples,'median_seconds':float(np.median(samples))}
def hist(a):
 k,n=np.unique(np.asarray(a),return_counts=True);return {str(int(x)):int(y) for x,y in zip(k,n)}
for profile in ['uniform','paper_ld']:
 layout,groups=joint_data(profile)
 for item,data in zip(layout,groups):
  ld=item['ld'];t=data[0];a=v[3]+jnp.pi;tau=(t-v[6])*jnp.exp(-v[5]);w=-v[2]*jnp.sin(a)+tau*jnp.cos(a)+1j*(v[2]*jnp.cos(a)+tau*jnp.sin(a));b.block_tree(w)
  row={'profile':profile,'ld':ld,'n':len(t)};print('START',row,flush=True)
  pre=jax.jit(lambda vv,ww:_binary_prefilter(ww,jnp.exp(vv[4]),ld,jnp.exp(vv[0]),jnp.exp(vv[1])))
  inputs,row['prefilter']=timed(pre,v,w);mu,accepted,error,scale=inputs;mask=accepted & jnp.isfinite(scale) & jnp.isfinite(error) & (error<=_CPU_MULTIPOLE_GATE*scale);mask=np.asarray(mask)
  row['prefilter_initial_rejected']=int((~np.asarray(accepted)).sum());row['full_count']=int((~mask).sum())
  full=jax.jit(lambda vv,ww,mm,aa,ee,ss:mag_binary_cpu_one_shot_hybrid_lightcurve(ww,mm,aa,ee,ss,jnp.exp(vv[4]),s=jnp.exp(vv[0]),q=jnp.exp(vv[1]),u1=ld))
  r,row['full_after_prefilter']=timed(full,v,w,*inputs);row['stage_histogram']=hist(r.tier);row['status_histogram']=hist(r.status);row['slice_histogram_full']=hist(np.asarray(r.n_radial_nodes)[~mask])
  bypass=(mu,jnp.ones_like(accepted),jnp.zeros_like(error),jnp.ones_like(scale));_,row['scheduler_no_full']=timed(full,v,w,*bypass)
  public=jax.jit(make_mag('microjax',ld));A,row['public_magnification']=timed(public,v,t)
  row['split_public_max_absolute_difference']=float(np.max(abs(np.asarray(A)-np.asarray(r.magnification))));row['split_public_max_relative_difference']=float(np.max(abs(np.asarray(A)-np.asarray(r.magnification))/np.maximum(abs(np.asarray(A)),1.)));row['split_public_close_1e12']=bool(np.allclose(np.asarray(A),np.asarray(r.magnification),rtol=1e-12,atol=1e-12));assert np.isfinite(np.asarray(A)).all() and np.isfinite(np.asarray(r.magnification)).all();(HERE/'partial.json').write_text(json.dumps(row,indent=2)+'\n')
  def roots(vv,ww):
   lens=binary_geometry(jnp.exp(vv[0]),jnp.exp(vv[1]));return _images_point_source(ww-lens.shifted,nlenses=2,a=lens.a,e1=lens.e1)
  _,row['point_roots_only']=timed(jax.jit(roots),v,w)
  lc=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-3,finite_source_reltol=1e-3),limb_darkening=b.LimbDarkening.linear(ld));rr=lc(np.asarray(t),p,with_diagnostics=True);row['lc_integral_count']=int(np.asarray(rr.support_required).sum());row['lc_value_converged']=int(np.asarray(rr.value_converged).sum());row['lc_microjax_max_relative_difference']=float(np.max(abs(np.asarray(rr.magnifications)-np.asarray(A))/abs(np.asarray(rr.magnifications))))
  np.savez_compressed(HERE/(profile+'_'+str(ld)+'_routes.npz'),times=np.asarray(t),microjax_full=~mask,lc_full=np.asarray(rr.support_required),microjax_stage=np.asarray(r.tier),microjax_n_slices=np.asarray(r.n_radial_nodes))
  rows.append(row);save();print('DONE',json.dumps(row),flush=True);jax.clear_caches()
(HERE/'completion.json').write_text(json.dumps({'complete':True,'groups':len(rows),'parameters':p,'native_sha256':b.digest(b.lcbinint_native.__file__),'cpu_affinity':sorted(os.sched_getaffinity(0))},indent=2)+'\n')
