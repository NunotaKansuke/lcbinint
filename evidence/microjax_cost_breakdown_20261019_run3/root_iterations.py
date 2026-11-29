from pathlib import Path
import sys,os,ast,json,time,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'evidence/kb230598_hmc_gradient_20261019'))
from common import *
HERE=Path(__file__).resolve().parent
import microjax.poly_solver as module
from microjax.coeffs import _poly_coeffs_binary
from microjax.inverse_ray.geometry.lens import binary_geometry
source=Path(module.__file__).read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='poly_roots_EA');node.name='counted_roots';node.decorator_list=[]
for n in ast.walk(node):
 if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='while_loop':n.targets=[ast.Tuple(elts=[ast.Name(id=x,ctx=ast.Store()) for x in ['iterations','roots','done']],ctx=ast.Store())]
assert isinstance(node.body[-1],ast.Return);node.body[-1]=ast.Return(value=ast.Tuple(elts=[ast.Name(id=x,ctx=ast.Load()) for x in ['roots','iterations','done']],ctx=ast.Load()));tree=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]));code=ast.unparse(tree);(HERE/'instrumented_ea.py').write_text(code+'\n');namespace=dict(vars(module));exec(compile(tree,str(HERE/'instrumented_ea.py'),'exec'),namespace);counted=namespace['counted_roots']
layout,groups=joint_data('uniform');t=groups[0][0];v=jnp.asarray(vector);alpha=v[3]+jnp.pi;tau=(t-v[6])*jnp.exp(-v[5]);w=-v[2]*jnp.sin(alpha)+tau*jnp.cos(alpha)+1j*(v[2]*jnp.cos(alpha)+tau*jnp.sin(alpha));lens=binary_geometry(jnp.exp(v[0]),jnp.exp(v[1]));coeffs=_poly_coeffs_binary(w-lens.shifted,lens.a,lens.e1)
fn=jax.jit(jax.vmap(counted));roots,iterations,done=fn(coeffs);b.block_tree((roots,iterations,done));ref=module.poly_roots(coeffs);b.block_tree(ref);its=np.asarray(iterations);complete=np.asarray(done).all(axis=1);keys,counts=np.unique(its,return_counts=True)
row={'n':len(its),'iteration_histogram':{str(int(k)):int(c) for k,c in zip(keys,counts)},'iteration_percentiles':dict(zip(['min','q25','median','q75','q95','max'],map(float,np.percentile(its,[0,25,50,75,95,100])))),'cap100':int((its==100).sum()),'not_all_roots_done':int((~complete).sum()),'max_absolute_root_difference_to_unmodified':float(np.max(abs(np.asarray(roots)-np.asarray(ref)))),'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'distance_bins':[]}
abs_tau=np.asarray(abs(tau))
for lo,hi in [(0,1),(1,10),(10,100),(100,float('inf'))]:
 mask=(abs_tau>=lo)&(abs_tau<hi)
 if mask.any():row['distance_bins'].append({'abs_tau_min':lo,'abs_tau_max':None if hi==float('inf') else hi,'n':int(mask.sum()),'median_iterations':float(np.median(its[mask])),'cap100':int(((its==100)&mask).sum())})
row['root_batching_controls']=[]
for size in [256,1024,4096]:
 def tiled(cc):
  pad=(-cc.shape[0])%size;data=jnp.concatenate([cc,jnp.repeat(cc[-1:],pad,axis=0)]);return jax.lax.map(module.poly_roots,data.reshape((-1,size,6))).reshape((-1,5))[:cc.shape[0]]
 active=jax.jit(tiled);out=active(coeffs);b.block_tree(out);samples=[]
 for _ in range(3):
  start=time.perf_counter();out=active(coeffs);b.block_tree(out);samples.append(time.perf_counter()-start)
 row['root_batching_controls'].append({'batch_size':size,'samples_seconds':samples,'median_seconds':float(np.median(samples)),'max_absolute_root_difference':float(np.max(abs(np.asarray(out)-np.asarray(ref))))});print('TILED',row['root_batching_controls'][-1],flush=True)
(HERE/'root_iterations.json').write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True)
