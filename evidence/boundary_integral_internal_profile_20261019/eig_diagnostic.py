from pathlib import Path
import sys,os,json,time,math
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'evidence/kb230598_hmc_gradient_20261019'))
from common import *
HERE=Path(__file__).resolve().parent
from microjax.inverse_ray.lightcurve import _binary_prefilter
from microjax.inverse_ray.cpu.lightcurve import mag_binary_cpu_one_shot_hybrid_lightcurve
BASE=ROOT/'evidence/boundary_integral_comparison_20261019_run2';data=np.load(BASE/'uniform_0.0_common.npz');w=jnp.asarray(data['x']+1j*data['y']);v=jnp.asarray(vector);mu,accepted,error,scale=jax.jit(lambda vv,ww:_binary_prefilter(ww,jnp.exp(vv[4]),0.,jnp.exp(vv[0]),jnp.exp(vv[1])))(v,w);b.block_tree((mu,accepted,error,scale))
original_eig=jnp.linalg.eigvals;captured={};counter={}
def record(matrix):
 matrix=np.asarray(matrix);key=str(matrix.shape[-1])+'_'+str(matrix.dtype);flat=matrix.reshape((-1,matrix.shape[-1],matrix.shape[-1]));counter[key]=counter.get(key,0)+len(flat);captured.setdefault(key,[]).append(flat.copy())
def counted(matrix,*args,**kwargs):
 jax.debug.callback(record,matrix,ordered=True)
 return original_eig(matrix,*args,**kwargs)
jnp.linalg.eigvals=counted
try:
 fn=jax.jit(lambda vv,ww,mm,ee,ss:mag_binary_cpu_one_shot_hybrid_lightcurve(ww,mm,jnp.zeros_like(mm,dtype=bool),ee,ss,jnp.exp(vv[4]),s=jnp.exp(vv[0]),q=jnp.exp(vv[1]),u1=0.))
 out=fn(v,w,mu,error,scale);b.block_tree(out);jax.effects_barrier()
finally:jnp.linalg.eigvals=original_eig
row={'counter':counter,'n':len(w),'capture_value_max_relative_difference':float(np.max(abs(np.asarray(out.magnification)-data['micro_values'][-1])/abs(data['micro_values'][-1]))),'root_only_timings':[]};assert row['capture_value_max_relative_difference']<1e-3
jax.clear_caches()
for key,parts in captured.items():
 a=np.concatenate(parts,axis=0);np.savez_compressed(HERE/('captured_eig_'+key+'.npz'),matrices=a);arg=jnp.asarray(a);fn=jax.jit(lambda aa:original_eig(aa));start=time.monotonic();val=fn(arg);b.block_tree(val);first=time.monotonic()-start;samples=[]
 for _ in range(5):
  start=time.perf_counter();val=fn(arg);b.block_tree(val);samples.append(time.perf_counter()-start)
 row['root_only_timings'].append({'key':key,'matrix_count':len(a),'degree':int(a.shape[-1]),'dtype':str(a.dtype),'first_seconds':first,'samples_seconds':samples,'median_seconds':float(np.median(samples))});print(row['root_only_timings'][-1],flush=True)
row['bare_eig_sum_median_seconds']=sum(r['median_seconds'] for r in row['root_only_timings']);(HERE/'eig_diagnostic.json').write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True)
