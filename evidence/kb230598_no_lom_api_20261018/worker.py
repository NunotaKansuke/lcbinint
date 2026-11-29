from common import *

def save(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def run(lib):
 epochs=np.load(info['epochs_path']);folder=HERE/'shards'/lib;folder.mkdir(parents=True,exist_ok=True);functions={};coeff={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025}
 provenance={'library':lib,'input_sha256':b.digest(HERE/'inputs.json'),'common_sha256':b.digest(HERE/'common.py'),'worker_sha256':b.digest(__file__),'native_lc_sha256':b.digest(b.lcbinint_native.__file__),'affinity':sorted(os.sched_getaffinity(0)),'rounds':7,'scope':'annual parallax trajectory + magnification; no LOM; one public curve call per dataset; no padding, chunking or outer epoch map'};save(folder/'provenance.json',provenance)
 for d in info['datasets']:
  name=d['name'];times=epochs[name];arg=times if lib=='vbm' else jnp.asarray(times);phases={}
  for profile,ld in [('uniform',0.),('paper_ld',coeff[d['band']])]:
   target=folder/(name+'__'+profile+'.json')
   if target.exists():continue
   if ld not in functions:functions[ld]=make_call(lib,ld)
   fn=functions[ld]
   def make_invoke(active_fn,active_profile):
    def invoke(label):
     save(HERE/'progress.json',{'library':lib,'dataset':name,'profile':active_profile,'phase':label,'pid':os.getpid(),'updated_unix':time.time()})
     start=time.perf_counter_ns();r=active_fn(arg)
     if lib!='vbm':b.block_tree(r)
     sec=(time.perf_counter_ns()-start)/1e9
     return sec,np.asarray(r[0] if lib=='vbm' else r)
    return invoke
   invoke=make_invoke(fn,profile);first,_=invoke('first');invoke('warmup');phases[profile]={'invoke':invoke,'first':first,'ld':ld,'samples':[],'values':[],'target':target}
  for i in range(7):
   order=list(phases)
   if i%2:order.reverse()
   for profile in order:
    a=phases[profile];sec,values=a['invoke']('steady-'+str(i));a['samples'].append(sec);a['values'].append(values)
  for profile,a in phases.items():
   vals=np.stack(a['values']);samples=np.array(a['samples']);np.savez_compressed(folder/(name+'__'+profile+'.npz'),times=times,values=vals)
   row={'dataset':name,'band':d['band'],'profile':profile,'ld':a['ld'],'n':len(times),'first_seconds':a['first'],'samples_seconds':samples.tolist(),'median_seconds':float(np.median(samples)),'q25_seconds':float(np.quantile(samples,.25)),'q75_seconds':float(np.quantile(samples,.75)),'finite_all_repeats':bool(np.isfinite(vals).all()),'finite_last':int(np.isfinite(vals[-1]).sum()),'max_relative_repeat_span':float(np.nanmax(np.ptp(vals,axis=0)/np.maximum(abs(vals[-1]),1e-300))),'provenance':provenance};save(a['target'],row);print(lib,name,profile,row['median_seconds'],row['finite_last'],'/',len(times),flush=True)
  # Each dataset has its actual shape; free compiled shape variants rather
  # than padding observations or retaining every executable in memory.
  if lib!='vbm':jax.clear_caches()
 save(HERE/'progress.json',{'library':lib,'phase':'finished','updated_unix':time.time()})

if __name__=='__main__':run(sys.argv[1])
