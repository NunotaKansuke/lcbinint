from pathlib import Path
import csv,time,statistics,sys
sys.argv.extend(['uniform','1'])
exec(Path('measure.py').read_text().split("stem=f'")[0])
m,f=funcs[.001];ad=AutodiffVBM();ad.Tol=ad.RelTol=.001
idx=jnp.array([0,1,4,5])
@jax.jit
def av(p,t):return ad.BinaryLightCurve(p.at[idx].set(jnp.log(p[idx])),t)[0]
with (out/'uniform-cost.tsv').open('w') as fo:
 writer=csv.writer(fo,delimiter='\t');writer.writerow(['id','value','gradient','nv','ng','ad_value_us','ad_gradient_us'])
 for ir,r in enumerate(rows):
  s,q,y,rho,t=map(float,[r[k] for k in ('s','q','y','rho','time')]);p=dict(s=s,q=q,u0=-y,alpha=0.,rho=rho,tE=1.,t0=0.);epoch=np.array([t])
  v=m(epoch,p,with_diagnostics=True);g=m(epoch,p,with_gradient=True,with_diagnostics=True)
  times=[[],[]]
  if ir%10==0:
   th=jnp.array([p[k] for k in names]);ts=jnp.array(epoch)
   for rep in range(6):
    for i in ([0,1] if rep%2 else [1,0]):
     tic=time.perf_counter_ns();jax.block_until_ready((av,f)[i](th,ts));dt=(time.perf_counter_ns()-tic)/1e3
     if rep:times[i].append(dt)
  writer.writerow([r['geom_id'],v.finite_source_method_name[0],g.finite_source_method_name[0],v.node_evaluations[0],g.node_evaluations[0],*[statistics.median(z) if z else '' for z in times]])
