from pathlib import Path
import sys,os,json,time,ast,traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'evidence/kb230598_hmc_gradient_20261019'))
from common import *
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));os.environ['XDG_CACHE_HOME']=str(HERE/'cache')
import _boundary_integral_bench as native
import microjax.inverse_ray.cpu.one_shot as one
from microjax.inverse_ray.lightcurve import _binary_prefilter
from microjax.inverse_ray.cpu.lightcurve import mag_binary_cpu_one_shot_hybrid_lightcurve
BASE=ROOT/'evidence/boundary_integral_comparison_20261019_run2';v=jnp.asarray(vector);rows=[]
source=Path(one.__file__).read_text();namespace=dict(vars(one))
def extracted(original,target,argument,replace_target):
 node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==original);node.name=target;node.decorator_list=[];node.args.args.insert(0,ast.arg(arg=argument));found=0
 for item in node.body:
  if isinstance(item,ast.Assign):
   names={x.id for a in item.targets for x in ast.walk(a) if isinstance(x,ast.Name)}
   if replace_target in names and isinstance(item.value,ast.Call):item.value=ast.Name(id=argument,ctx=ast.Load());found+=1
 assert found==1,(original,found);module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]));(HERE/(target+'.py')).write_text(ast.unparse(module)+'\n');exec(compile(module,str(HERE/(target+'.py')),'exec'),namespace);return namespace[target]
geometry_from_trace=extracted('_prepare_one_shot_geometry','geometry_from_trace','trace_input','image_limb')
uniform_from_geometry=extracted('mag_uniform_cpu_one_shot','uniform_from_geometry','prepared_input','prepared')
ld_from_geometry=extracted('mag_limb_dark_cpu_one_shot','ld_from_geometry','prepared_input','geometry')
def measure(fn,*args):
 start=time.monotonic();out=fn(*args);b.block_tree(out);first=time.monotonic()-start;ss=[]
 for _ in range(5):
  start=time.perf_counter();out=fn(*args);b.block_tree(out);ss.append(time.perf_counter()-start)
 return out,{'first_seconds':first,'samples_seconds':ss,'median_seconds':float(np.median(ss))}
for profile,ld in [('uniform',0.),('paper_ld',.5281),('paper_ld',.614175),('paper_ld',.70025)]:
 key=profile+'_'+str(ld);data=np.load(BASE/(key+'_common.npz'));x=data['x'];y=data['y'];w=jnp.asarray(x+1j*y);row={'profile':profile,'ld':ld,'n':len(x)};print('START',key,len(x),flush=True)
 pre=jax.jit(lambda vv,ww:_binary_prefilter(ww,jnp.exp(vv[4]),ld,jnp.exp(vv[0]),jnp.exp(vv[1])));mu,accept,error,scale=pre(v,w);b.block_tree((mu,accept,error,scale))
 full=jax.jit(lambda vv,ww,mm,ee,ss:mag_binary_cpu_one_shot_hybrid_lightcurve(ww,mm,jnp.zeros_like(mm,dtype=bool),ee,ss,jnp.exp(vv[4]),s=jnp.exp(vv[0]),q=jnp.exp(vv[1]),u1=ld))
 original,row['micro_whole']=measure(full,v,w,mu,error,scale);print('WHOLE',row['micro_whole']['median_seconds'],flush=True)
 trace=jax.jit(lambda vv,ww:jax.lax.map(lambda point:one._trace_state(point,jnp.exp(vv[4]),s=jnp.exp(vv[0]),q=jnp.exp(vv[1]),n_limb=64),ww))
 traces,row['micro_limb_trace']=measure(trace,v,w)
 prepare=jax.jit(lambda vv,ww,tr:jax.lax.map(lambda a:geometry_from_trace(a[0],a[1],jnp.exp(vv[4]),s=jnp.exp(vv[0]),q=jnp.exp(vv[1]),n_limb=64,external_available=True),(tr,ww)))
 prepared,row['micro_support_routing']=measure(prepare,v,w,traces)
 def solve(vv,ww,pp,mm):
  def point(a):
   if ld==0.:return uniform_from_geometry(a[0],a[1],jnp.exp(vv[4]),s=jnp.exp(vv[0]),q=jnp.exp(vv[1]),n_limb=64,external_magnification=a[2])
   return ld_from_geometry(a[0],a[1],jnp.exp(vv[4]),s=jnp.exp(vv[0]),q=jnp.exp(vv[1]),u1=ld,n_limb=64,external_magnification=a[2])
  return jax.lax.map(point,(pp,ww,mm))
 solved,row['micro_selected_kernel']=measure(jax.jit(solve),v,w,prepared,mu)
 row['micro_split_max_relative_difference']=float(np.max(abs(np.asarray(solved.magnification)-np.asarray(original.magnification))/abs(np.asarray(original.magnification))));row['micro_split_status_matches']=bool(np.array_equal(np.asarray(solved.status),np.asarray(original.status)));assert row['micro_split_max_relative_difference']<1e-3
 keys,counts=np.unique(np.asarray(prepared.route),return_counts=True);row['route_histogram']={str(int(k)):int(n) for k,n in zip(keys,counts)}
 stages=[];lctime=[];values=[]
 for _ in range(5):
  start=time.perf_counter();out=native.forced(x,y,p['s'],p['q'],p['rho'],ld,1e-3);lctime.append(time.perf_counter()-start);stages.append(np.asarray(out['stages']));values.append(np.asarray(out['mu']))
 row['lc_whole']={'samples_seconds':lctime,'median_seconds':float(np.median(lctime))};row['lc_counter_max_relative_difference_to_baseline']=float(np.max(abs(values[-1]-data['lc_values'][-1])/abs(data['lc_values'][-1])));assert row['lc_counter_max_relative_difference_to_baseline']<1e-3
 stage_names=['seed_seconds','planning_seconds','integration_seconds','seeds','radius_probes','bands','reused_nodes','unique_nodes','root_anchors','panels','invariant_count_probes','sturm_count_probes'];totals=np.asarray(stages).sum(axis=1);row['lc_stages']={name:{'sum_by_repetition':totals[:,i].tolist(),'median_sum':float(np.median(totals[:,i]))} for i,name in enumerate(stage_names)}
 row['lc_node_evaluations']=int(np.asarray(out['nodes']).sum());row['micro_reported_quadrature_nodes']=int(np.asarray(original.n_radial_nodes).sum());row['lc_value_converged']=int(np.asarray(out['value_converged']).sum())
 np.savez_compressed(HERE/(key+'_stages.npz'),times=data['times'],lc_stages=np.asarray(stages),lc_values=np.asarray(values),micro_values=np.asarray(original.magnification),micro_split_values=np.asarray(solved.magnification),micro_routes=np.asarray(prepared.route),micro_quadrature_nodes=np.asarray(original.n_radial_nodes),lc_nodes=np.asarray(out['nodes']))
 if profile=='uniform':
  try:
   with jax.profiler.trace(str(HERE/'trace_uniform'),create_perfetto_trace=True):
    observed=full(v,w,mu,error,scale);b.block_tree(observed)
   row['trace_complete']=True
  except Exception:row['trace_error']=traceback.format_exc()
 rows.append(row);(HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n');print('DONE',json.dumps(row),flush=True);jax.clear_caches()
(HERE/'completion.json').write_text(json.dumps({'complete':True,'groups':len(rows),'native_sha256':b.digest(b.lcbinint_native.__file__),'module_sha256':b.digest(native.__file__)},indent=2)+'\n')
