from common import *
import traceback
rows=[];directions=np.random.default_rng(117).normal(size=(3,7));directions/=np.linalg.norm(directions,axis=1)[:,None];directions*=np.array([1.,1.,.01,1.,1.,1.,.1]);v=jnp.asarray(vector)
for lib in ['lcbinint','autodiff_vbm','microjax','microlux']:
 for profile in ['uniform','paper_ld']:
  layout,args=joint_data(profile,subset=True);objective=make_joint(lib,layout);value=jax.jit(objective);entry={'library':lib,'profile':profile,'layout':layout,'n':sum(g['n'] for g in layout),'method':'reverse_value_and_grad'};start=time.monotonic()
  try:
   fn=jax.jit(jax.value_and_grad(objective));r=fn(v,args);b.block_tree(r)
  except Exception:
   entry['reverse_error']=traceback.format_exc();entry['method']='forward_with_value_aux'
   def aux(v,groups):
    x=objective(v,groups);return x,x
   forward=jax.jacfwd(aux,argnums=0,has_aux=True)
   def ordered(v,groups):
    g,x=forward(v,groups);return x,g
   fn=jax.jit(ordered)
   try:r=fn(v,args);b.block_tree(r)
   except Exception:
    entry['forward_error']=traceback.format_exc();entry['supported']=False;rows.append(entry);(HERE/'gradient-gate.json').write_text(json.dumps(rows,indent=2)+'\n');print(lib,profile,'unsupported',flush=True);continue
  loss,grad=map(np.asarray,r);assert np.isfinite(loss).all() and np.isfinite(grad).all();entry.update(supported=True,first_seconds=time.monotonic()-start,loss=float(loss),gradient=grad.tolist(),primal_objective=float(np.asarray(value(v,args))))
  hlo=fn.lower(v,args).compile().as_text();(HERE/(lib+'_'+profile+'_gradient_hlo.txt')).write_text(hlo);entry['custom_call_targets']=[line.strip() for line in hlo.splitlines() if 'custom_call_target=' in line]
  fd=[]
  for i,d in enumerate(directions):
   directional=float(np.dot(grad,d))
   for h in [1e-3,1e-4,1e-5]:
    plus=value(v+h*jnp.asarray(d),args);minus=value(v-h*jnp.asarray(d),args);b.block_tree((plus,minus));difference=float((plus-minus)/(2*h));fd.append({'direction':i,'h':h,'autodiff':directional,'central_difference':difference,'relative_error':abs(difference-directional)/max(abs(difference),abs(directional),1.)})
  entry['directional_fd_sweep']=fd;rows.append(entry);(HERE/'gradient-gate.json').write_text(json.dumps(rows,indent=2)+'\n');print(lib,profile,'supported',entry['method'],'sec',entry['first_seconds'],'gradient',grad.tolist(),flush=True);jax.clear_caches()
(HERE/'gradient-gate-complete.json').write_text(json.dumps({'complete':True,'conditions':len(rows),'supported':sum(r['supported'] for r in rows)},indent=2)+'\n')
