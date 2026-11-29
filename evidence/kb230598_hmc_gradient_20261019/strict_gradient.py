from common import *
rows=[];v=jnp.asarray(vector);directions=np.random.default_rng(117).normal(size=(3,7));directions/=np.linalg.norm(directions,axis=1)[:,None];directions*=np.array([1.,1.,.01,1.,1.,1.,.1])
for lib in ['lcbinint','autodiff_vbm']:
 for profile in ['uniform','paper_ld']:
  layout,args=joint_data(profile,subset=True,stress=True)
  for tol in [1e-5,1e-7]:
   obj=make_joint(lib,layout,tol);fn=jax.jit(jax.value_and_grad(obj));vf=jax.jit(obj);loss,g=fn(v,args);b.block_tree((loss,g));row={'library':lib,'profile':profile,'tolerance':tol,'n':sum(x['n'] for x in layout),'loss':float(loss),'gradient':np.asarray(g).tolist(),'directions':[]}
   for i,d in enumerate(directions):
    d=jnp.asarray(d);ad=float(jnp.dot(g,d))
    for h in [1e-4,1e-5,1e-6]:
     plus=vf(v+h*d,args);minus=vf(v-h*d,args);b.block_tree((plus,minus));fd=float((plus-minus)/(2*h));sample={'direction':i,'h':h,'ad':ad,'fd':fd,'scaled_error':abs(ad-fd)/max(1.,abs(ad),abs(fd))}
     if lib=='lcbinint':
      a=fn(v+h*d,args);z=fn(v-h*d,args);b.block_tree((a,z));same=float((a[0]-z[0])/(2*h));sample.update(same_gradient_engine_fd=same,same_gradient_engine_scaled_error=abs(ad-same)/max(1.,abs(ad),abs(same)))
     row['directions'].append(sample)
   rows.append(row);(HERE/'strict-gradient.json').write_text(json.dumps(rows,indent=2)+'\n');print(lib,profile,tol,'grad',row['gradient'],flush=True);jax.clear_caches()
(HERE/'strict-gradient-complete.json').write_text(json.dumps({'complete':True,'conditions':len(rows)})+'\n')
