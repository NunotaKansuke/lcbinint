from pathlib import Path
import os,sys,json,importlib.util,time,argparse
os.environ['PYTHONDONTWRITEBYTECODE']='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['XDG_CACHE_HOME']=str(HERE/'cache');os.environ['MPLCONFIGDIR']=str(HERE/'mpl')
spec=importlib.util.spec_from_file_location('bench',ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
np,jax,jnp=b.np,b.jax,b.jnp
from lcbinint_jax.cpp_backend import binary_algebraic_boundary_batch_ffi as lc_mag
from autodiff_vbm import binary_mag_from_trajectory as ad_mag,binary_mag_limb_darkening_from_trajectory as ad_ld
from microlux import binary_mag_from_trajectory as lux_mag
CHUNK=256;ROUNDS=7

def save(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def run(lib):
 info=json.loads((HERE/'inputs.json').read_text());p=info['params'];q=p['q'];rho=p['rho'];vector=info['vbm_vector'];ld_band={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025};functions={};outdir=HERE/'shards'/lib;outdir.mkdir(parents=True,exist_ok=True)
 def factory(ld):
  if lib in {'vbm_geometry','vbm_full'}:
   c=b.VBM();c.SetObjectCoordinates(info['sky']['coordinates']);c.Tol=c.RelTol=1e-3;c.a1=ld;c.a2=0.
   if lib=='vbm_full':return lambda t:c.BinaryLightCurveKepler(vector,t)
   return lambda a:[c.BinaryMag2(z[2],q,z[0],z[1],rho) for z in a]
  if lib=='autodiff_full':
   c=b.AutodiffVBM();c.SetObjectCoordinates(info['sky']['coordinates']);c.Tol=c.RelTol=1e-3
   return jax.jit(lambda t:c.BinaryLightCurveKepler(jnp.asarray(vector),t,a1=ld or None)[0])
  if lib=='lcbinint':return jax.jit(lambda a:jax.lax.map(lambda z:lc_mag(z[:1],z[1:2],z[2],q,rho,limb_c=ld,absolute_tolerance=1e-3,relative_tolerance=1e-3)[0],a))
  if lib=='microjax':return jax.jit(lambda a:jax.lax.map(lambda z:b.microjax_mag_binary(jnp.reshape(z[0]+1j*z[1],(1,)),rho,s=z[2],q=q,u1=ld,backend='cpu')[0],a))
  if lib=='microlux':return jax.jit(lambda a:lux_mag(a[:,0]+1j*a[:,1],rho,q,a[:,2],tol=1e-3,retol=1e-3,limb_darkening_coeff=ld or None))
  if lib=='autodiff_vbm':return jax.jit(lambda a:ad_mag(a[:,0],a[:,1],rho,q,a[:,2],tol=1e-3,retol=1e-3) if ld==0 else ad_ld(a[:,0],a[:,1],rho,q,a[:,2],a1=ld,tol=1e-3,retol=1e-3))
  raise ValueError(lib)
 native=lib.startswith('vbm_');full=lib.endswith('_full');provenance={'library':lib,'input_sha256':b.digest(HERE/'inputs.json'),'worker_sha256':b.digest(__file__),'native_lc_sha256':b.digest(b.lcbinint_native.__file__),'affinity':sorted(os.sched_getaffinity(0)),'chunk_size':CHUNK,'rounds':ROUNDS,'api_scope':'full_parallax_kepler' if full else 'fixed_parallax_kepler_geometry'}
 save(outdir/'provenance.json',provenance)
 for d in info['datasets']:
  name=d['name'];g=np.load(HERE/'geometry'/(name+'.npz'));times=g['times'];n=len(times);xyz=np.column_stack([g['x'],g['y'],g['separation']]);inputs=times if full else xyz
  pad=(-n)%CHUNK;inputs=np.concatenate([inputs,np.repeat(inputs[-1:],pad,axis=0)]) if pad else inputs
  chunks=[inputs[i:i+CHUNK] for i in range(0,len(inputs),CHUNK)]
  if not native:chunks=[jnp.asarray(a) for a in chunks]
  phases={}
  for profile,ld in [('uniform',0.),('paper_ld',ld_band[d['band']])]:
   target=outdir/(name+'__'+profile+'.json')
   if target.exists():continue
   is_first=ld not in functions
   if is_first:functions[ld]=factory(ld)
   fn=functions[ld];samples=[];values=[]
   def call(phase):
    save(HERE/'progress.json',{'library':lib,'dataset':name,'profile':profile,'phase':phase,'pid':os.getpid(),'updated_unix':time.time()})
    start=time.perf_counter_ns();results=[fn(a) for a in chunks]
    if not native:
     for a in results:b.block_tree(a)
    seconds=(time.perf_counter_ns()-start)/1e9
    arr=np.concatenate([np.asarray(a[0] if lib=='vbm_full' else a) for a in results])[:n]
    return seconds,arr
   first,arr=call('first');call('warmup');phases[profile]={'ld':ld,'first':first,'graph_first_for_ld':is_first,'samples':samples,'values':values,'call':call,'fn':fn,'target':target}
   # Capture each phase's callable and metadata before the alternating rounds.
   def make_call(active_fn,active_profile):
    def active_call(label):
     save(HERE/'progress.json',{'library':lib,'dataset':name,'profile':active_profile,'phase':label,'pid':os.getpid(),'updated_unix':time.time()})
     start=time.perf_counter_ns();results=[active_fn(a) for a in chunks]
     if not native:
      for a in results:b.block_tree(a)
     sec=(time.perf_counter_ns()-start)/1e9
     arr=np.concatenate([np.asarray(a[0] if lib=='vbm_full' else a) for a in results])[:n]
     return sec,arr
    return active_call
   phases[profile]['call']=make_call(fn,profile)
  for round_index in range(ROUNDS):
   order=list(phases)
   if round_index%2:order.reverse()
   for profile in order:
    phase=phases[profile];sec,arr=phase['call']('steady-'+str(round_index));phase['samples'].append(sec);phase['values'].append(arr)
  for profile,phase in phases.items():
   vals=np.stack(phase['values']);timing=np.array(phase['samples']);np.savez_compressed(outdir/(name+'__'+profile+'.npz'),times=times,values=vals)
   row={'dataset':name,'band':d['band'],'profile':profile,'ld':phase['ld'],'n':n,'evaluated_epochs_per_call':len(inputs),'first_seconds':phase['first'],'first_graph_for_ld':phase['graph_first_for_ld'],'samples_seconds':timing.tolist(),'median_seconds':float(np.median(timing)),'q25_seconds':float(np.quantile(timing,.25)),'q75_seconds':float(np.quantile(timing,.75)),'finite_all_repeats':bool(np.isfinite(vals).all()),'finite_last':int(np.isfinite(vals[-1]).sum()),'max_relative_repeat_span':float(np.nanmax(np.ptp(vals,axis=0)/np.maximum(abs(vals[-1]),1e-300))),'provenance':provenance}
   save(phase['target'],row);print(lib,name,profile,'median',row['median_seconds'],'finite',row['finite_last'],'/',n,flush=True)
 save(HERE/'progress.json',{'library':lib,'phase':'finished','updated_unix':time.time()})

if __name__=='__main__':run(sys.argv[1])
