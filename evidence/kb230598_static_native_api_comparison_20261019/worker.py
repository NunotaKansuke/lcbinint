from common import *

def save(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def modules():
 result={}
 for name,module in list(sys.modules.items()):
  if name.split('.')[0] not in {'lcbinint','lcbinint_jax','microlux','microjax','autodiff_vbm','VBMicrolensing'}:continue
  path=getattr(module,'__file__',None)
  if path and Path(path).is_file():result[name]={'path':str(Path(path).resolve()),'sha256':b.digest(path)}
 return result

def run(lib):
 folder=HERE/'shards'/lib;folder.mkdir(parents=True,exist_ok=True);epochs=np.load(info['epochs_path']);functions={}
 provenance={'library':lib,'input_sha256':b.digest(HERE/'inputs.json'),'common_sha256':b.digest(HERE/'common.py'),'worker_sha256':b.digest(__file__),'native_lc_sha256':b.digest(b.lcbinint_native.__file__),'affinity':sorted(os.sched_getaffinity(0)),'rounds':9,'loaded_modules':modules(),'scope':'static trajectory + whole-series public magnification API; no parallax or LOM; no padding/chunking/outer epoch loop'};save(folder/'provenance.json',provenance)
 for d in info['datasets']:
  name=d['name'];times=epochs[name];arg=times if lib in ['lcbinint','vbm'] else jnp.asarray(times);phases={}
  for profile,ld in [('uniform',0.),('paper_ld',coeff[d['band']])]:
   target=folder/(name+'__'+profile+'.json')
   if target.exists():continue
   if ld not in functions:functions[ld]=make_call(lib,ld)
   def make_invoke(active_fn,active_profile):
    def invoke(label):
     save(HERE/'progress.json',{'library':lib,'dataset':name,'profile':active_profile,'phase':label,'pid':os.getpid(),'updated_unix':time.time()})
     start=time.perf_counter_ns();r=active_fn(arg)
     if lib not in ['lcbinint','vbm']:b.block_tree(r)
     sec=(time.perf_counter_ns()-start)/1e9
     return sec,r
    return invoke
   invoke=make_invoke(functions[ld],profile);first,r=invoke('first');invoke('warmup');phases[profile]={'invoke':invoke,'first':first,'ld':ld,'samples':[],'values':[],'target':target}
  for rep in range(9):
   order=list(phases)
   if rep%2:order.reverse()
   for profile in order:
    a=phases[profile];sec,r=a['invoke']('steady-'+str(rep));a['samples'].append(sec);a['values'].append(decode(lib,r));a['last']=r
  for profile,a in phases.items():
   vals=np.stack(a['values']);samples=np.asarray(a['samples']);raw={'times':times,'values':vals};extra={}
   if lib=='lcbinint':
    for field in ['status','value_converged','support_certified','support_required','seed_support_proven','frontier_discovery_completed']:
     raw[field]=np.asarray(getattr(a['last'],field))
    extra={'value_converged':int(raw['value_converged'].sum()),'support_required':int(raw['support_required'].sum()),'support_certified':int(raw['support_certified'].sum())}
   np.savez_compressed(folder/(name+'__'+profile+'.npz'),**raw)
   row={'dataset':name,'band':d['band'],'profile':profile,'ld':a['ld'],'n':len(times),'first_seconds':a['first'],'samples_seconds':samples.tolist(),'median_seconds':float(np.median(samples)),'q25_seconds':float(np.quantile(samples,.25)),'q75_seconds':float(np.quantile(samples,.75)),'finite_all_repeats':bool(np.isfinite(vals).all()),'finite_last':int(np.isfinite(vals[-1]).sum()),'max_relative_repeat_span':float(np.nanmax(np.ptp(vals,axis=0)/np.maximum(abs(vals[-1]),1e-300))),'provenance':provenance,**extra};save(a['target'],row);print(lib,name,profile,row['median_seconds'],row['finite_last'],'/',len(times),flush=True)
  if lib not in ['lcbinint','vbm']:jax.clear_caches()
 save(HERE/'progress.json',{'library':lib,'phase':'finished','updated_unix':time.time()})
if __name__=='__main__':run(sys.argv[1])
