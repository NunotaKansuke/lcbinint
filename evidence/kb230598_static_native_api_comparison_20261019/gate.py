from common import *
alltimes=np.sort(np.concatenate(list(np.load(info['epochs_path']).values())));near=alltimes[abs(alltimes-p['t0'])<10];t=np.unique(np.r_[alltimes[np.linspace(0,len(alltimes)-1,12,dtype=int)],near[np.linspace(0,len(near)-1,20,dtype=int)]]);rows=[];refs={}
for ld in [0.,.5281]:
 for lib in ['lcbinint','vbm','autodiff_vbm','microjax','microlux']:
  fn=make_call(lib,ld);arg=t if lib in ['lcbinint','vbm'] else jnp.asarray(t);start=time.monotonic();r=fn(arg)
  if lib not in ['lcbinint','vbm']:b.block_tree(r)
  a=decode(lib,r);assert np.isfinite(a).all(),lib
  if lib=='lcbinint':refs[ld]=a
  diff=float(np.max(abs(a-refs[ld])/np.maximum(abs(refs[ld]),1e-300)));rows.append({'library':lib,'ld':ld,'n':len(t),'first_seconds':time.monotonic()-start,'max_relative_difference_to_lc':diff,'values':a.tolist()});print(lib,ld,diff,flush=True)
  (HERE/'gate.json').write_text(json.dumps({'times':t.tolist(),'rows':rows,'finite_all':True,'scientific_accuracy_certified':False},indent=2)+'\n')
  assert diff<.02,(lib,ld,diff)
print('gate passed',flush=True)
