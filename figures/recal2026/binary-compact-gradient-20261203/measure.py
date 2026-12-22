import csv,json,os,sys,time,statistics,hashlib,subprocess,platform
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent;root=out.parents[2]
b=root/'build-accuracy-20261127/angular-main/ffi-build'
adroot=root.parent/'autodiff-vbm/.claude/worktrees/autodiff-vbm-performance-b905f4'
sys.meta_path[:]=[h for h in sys.meta_path if 'editable' not in str(h)]
sys.path[:0]=[str(b),str(adroot/'src')]
import lcbinint as lc, VBMicrolensing as V, jax,jax.numpy as jnp
from autodiff_vbm import AutodiffVBM,_autodiff_vbm_native,_autodiff_vbm_limb_native
jax.config.update('jax_enable_x64',True)
profile=sys.argv[1];grad=int(sys.argv[2]);pilot='--pilot' in sys.argv
c=.5 if profile=='linear' else 0.
def read(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
source=out.parent/'adaptive-vbm-six-panel-20261014/inputs.tsv'
fix=out.parent/'polar-relative-matched-six-panel-20261015/reference-adjudications.tsv'
ref={r['geom_id']:float(r['adjudicated_reference']) for r in read(fix)}
rows=[r for r in read(source) if r['profile']==profile]
if pilot:rows=rows[::max(1,len(rows)//10)]
def functions(tol):
 m=lc.LightCurve(lens='binary',ld_c=c,options=lc.Options(coordinates='vbm',binary_integration_chart='angular',finite_source_tol=tol,finite_source_reltol=tol))
 v=AutodiffVBM() if grad else V.VBMicrolensing();v.Tol=tol;v.RelTol=tol
 if not grad:
  v.a1=c
  return m,v.BinaryLightCurve
 idx=jnp.array([0,1,4,5])
 def flux(p,t):
  y=v.BinaryLightCurve(p.at[idx].set(jnp.log(p[idx])),t,a1=c or None)[0];return y,y
 return m,jax.jit(jax.jacfwd(flux,has_aux=True))
funcs={t:functions(t) for t in (.001,.0001)}
names=['s','q','u0','alpha','rho','tE','t0']
stem=f'{profile}-{grad}';path=out/(('pilot-' if pilot else '')+stem+'.tsv')
fields='geom_id profile grad target q rho a_finite mu vbm converged valid lc_us vbm_us ratio error vbm_error grad_difference diagnostic_mu_difference diagnostic_gradient_difference message'.split()
done=set()
if path.exists():done={(r['geom_id'],float(r['target'])) for r in read(path)}
with path.open('a',buffering=1) as f:
 writer=csv.DictWriter(f,fields,delimiter='\t')
 if not done:writer.writeheader()
 for r in rows:
  s,q,y,rho,t=map(float,[r[k] for k in ('s','q','y','rho','time')])
  p=dict(s=s,q=q,u0=-y,alpha=0.,rho=rho,tE=1.,t0=0.)
  epoch=np.array([t]);th=[p[k] for k in names];ts=epoch.tolist()
  if grad:th=jnp.array(th);ts=jnp.array(epoch)
  else:th=[np.log(s),np.log(q),-y,0.,np.log(rho),0.,0.]
  reference=ref.get(r['geom_id'],float(r['reference']))
  for tol,(model,v) in funcs.items():
   if (r['geom_id'],tol) in done:continue
   rec=dict(geom_id=r['geom_id'],profile=profile,grad=grad,target=tol,q=q,rho=rho,a_finite=reference)
   try:
    samples=[[],[]]
    for rep in range(4):
     for k in ([0,1] if (int(r['geom_id'])+rep)%2 else [1,0]):
      tic=time.perf_counter_ns()
      if k==0:a=model(epoch,p,with_gradient=bool(grad))
      elif grad:other=jax.block_until_ready(v(th,ts))
      else:other=v(th,ts)
      elapsed=(time.perf_counter_ns()-tic)/1e3
      if rep:samples[k].append(elapsed)
    mu=float(a.magnifications[0]);vb=float(other[1][0] if grad else other[0][0]);lt,vt=map(statistics.median,samples)
    rec.update(mu=mu,vbm=vb,converged=int(a.value_converged[0]),ratio=vt/lt,lc_us=lt,vbm_us=vt,error=abs(mu/reference-1),vbm_error=abs(vb/reference-1))
    if grad:
     g=a.gradients[0,[a.gradient_parameters.index(k) for k in names]];ag=np.asarray(other[0])[0]
     checked=model(epoch,p,with_gradient=True,with_diagnostics=True)
     rec.update(diagnostic_mu_difference=float(abs(checked.magnifications[0]/mu-1)),
                diagnostic_gradient_difference=float(np.max(abs(checked.gradients-a.gradients)/np.maximum(1.,abs(a.gradients)))))
     rec.update(valid=int(checked.gradient_valid[0]),grad_difference=np.max(abs(g-ag)/np.maximum(1,abs(ag))))
   except Exception as e:rec['message']=str(e).replace('\n',' ')
   writer.writerow(rec)
