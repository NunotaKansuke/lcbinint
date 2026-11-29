from common import *
alltimes=np.sort(np.concatenate(list(np.load(info['epochs_path']).values())));near=alltimes[abs(alltimes-p['t0'])<10];t=np.unique(np.r_[alltimes[np.linspace(0,len(alltimes)-1,12,dtype=int)],near[np.linspace(0,len(near)-1,20,dtype=int)]]);rows=[];hlo={}
for ld in [0.,.5281]:
 for lib in ['vbm','autodiff_vbm','lcbinint','microjax','microlux']:
  fn=make_call(lib,ld);arg=t if lib=='vbm' else jnp.asarray(t)
  start=time.monotonic();r=fn(arg)
  if lib!='vbm':b.block_tree(r)
  first=time.monotonic()-start;start=time.monotonic();r=fn(arg)
  if lib!='vbm':b.block_tree(r)
  sec=time.monotonic()-start;a=np.asarray(r[0] if lib=='vbm' else r);rows.append({'library':lib,'ld':ld,'values':a.tolist(),'finite':int(np.isfinite(a).sum()),'n':len(a),'first_seconds':first,'steady_seconds':sec})
  if lib not in ['vbm','autodiff_vbm']:
   text=fn.lower(arg).compile().as_text();(HERE/('optimized_'+lib+'_'+str(ld)+'.txt')).write_text(text)
   targets=[line.strip() for line in text.splitlines() if 'custom_call_target=' in line];hlo[lib+'/'+str(ld)]=targets
   assert not any('autodiff_vbm' in line.lower() or 'vbm_binary' in line.lower() for line in targets),targets
  (HERE/'gate.json').write_text(json.dumps({'rows':rows,'custom_call_targets':hlo},indent=2)+'\n');print(lib,ld,first,sec,'finite',np.isfinite(a).sum(),flush=True)
