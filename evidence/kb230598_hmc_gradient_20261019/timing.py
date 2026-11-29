from common import *
import traceback,hashlib
rows=[];v=jnp.asarray(vector)
for lib in [os.environ['BENCH_LIBRARY']]:
 for profile in [os.environ['BENCH_PROFILE']]:
  key=lib+'_'+profile;target=HERE/(key+'_timing.json')
  if target.exists():
   rows.append(json.loads(target.read_text()));continue
  layout,args=joint_data(profile);obj=make_joint(lib,layout);entry={'library':lib,'profile':profile,'layout':layout,'n':sum(g['n'] for g in layout),'method':'reverse_value_and_grad','tolerance':1e-3,'repetitions':7};print('START',key,flush=True)
  try:
   split=(lib=='microlux' and profile=='paper_ld');entry['split_ld_compilation']=split
   if split:
    objectives=[make_joint(lib,[item]) for item in layout];values=[jax.jit(f) for f in objectives];gradients=[jax.jit(jax.value_and_grad(f)) for f in objectives]
    def vf(v,groups):
     return sum(f(v,(a,)) for f,a in zip(values,groups))
    def fn(v,groups):
     outputs=[f(v,(a,)) for f,a in zip(gradients,groups)];return sum(r[0] for r in outputs),sum(r[1] for r in outputs)
   else:
    vf=jax.jit(obj);fn=jax.jit(jax.value_and_grad(obj))
   start=time.monotonic();primal=vf(v,args);b.block_tree(primal);entry['value_first_seconds']=time.monotonic()-start
   start=time.monotonic()
   try:out=fn(v,args);b.block_tree(out)
   except Exception:
    entry['reverse_error']=traceback.format_exc();entry['method']='forward_with_value_aux'
    def aux(v,groups):
     x=obj(v,groups);return x,x
    forward=jax.jacfwd(aux,argnums=0,has_aux=True)
    def ordered(v,groups):
     g,x=forward(v,groups);return x,g
    fn=jax.jit(ordered);start=time.monotonic();out=fn(v,args);b.block_tree(out)
   entry['gradient_first_seconds']=time.monotonic()-start;loss,grad=map(np.asarray,out);assert np.isfinite(loss).all() and np.isfinite(grad).all()
   entry.update(loss=float(loss),primal_loss=float(np.asarray(primal)),gradient=grad.tolist());samples={'value':[],'value_and_gradient':[]}
   for i in range(7):
    order=['value','value_and_gradient'] if i%2==0 else ['value_and_gradient','value']
    for kind in order:
     f=vf if kind=='value' else fn;start=time.perf_counter();r=f(v,args);b.block_tree(r);samples[kind].append(time.perf_counter()-start)
     print('REP',key,kind,i,samples[kind][-1],flush=True)
   entry['seconds']=samples;entry['median_seconds']={k:float(np.median(x)) for k,x in samples.items()};entry['success']=True
   entry['split_ld_compilation_requested']=entry.pop('split_ld_compilation');entry['value_compilation']='per_band_jit' if split else 'joint_jit';entry['gradient_compilation']='per_band_reverse' if split and entry['method']=='reverse_value_and_grad' else entry['method'];target.write_text(json.dumps(entry,indent=2)+'\n')
   hlo='\n'.join(f.lower(v,(a,)).compile().as_text() for f,a in zip(gradients,args)) if split and entry['method']=='reverse_value_and_grad' else fn.lower(v,args).compile().as_text();(HERE/(key+'_full_gradient_hlo.txt')).write_text(hlo);entry['custom_call_targets']=[line.strip() for line in hlo.splitlines() if 'custom_call_target=' in line]
  except Exception:
   entry['success']=False;entry['error']=traceback.format_exc();print(entry['error'],flush=True)
  target.write_text(json.dumps(entry,indent=2)+'\n');rows.append(entry);(HERE/'timings.json').write_text(json.dumps(rows,indent=2)+'\n');print('DONE',key,entry.get('median_seconds'),flush=True);jax.clear_caches()
(HERE/'timing-complete.json').write_text(json.dumps({'complete':True,'conditions':len(rows),'successful':sum(r['success'] for r in rows)},indent=2)+'\n')
