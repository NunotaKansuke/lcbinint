from pathlib import Path
import os,sys,json,statistics
root=Path.cwd();e=root/'evidence/orbital_cost_reduction_20261020'
exec(compile((root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
from hardware_counters import HardwareCounters
rows=[]
for profile in ['uniform','paper_ld']:
 groups={}
 for d in info['datasets']:
  ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append(epochs[d['name']])
 funs=[];inputs={mode:[] for mode in ['scalar','constant_vector','tiny_varying_vector']}
 for ld,items in sorted(groups.items()):
  t=np.concatenate(items);g=model(ld,orbit='static').finite_source_geometry(t,p);x=jnp.asarray(g.source_x);y=jnp.asarray(g.source_y);q=float(np.asarray(g.mass_ratio)[0]);s=float(np.asarray(g.separation)[0]);rho=p['rho']
  def make(x,y,q,rho,ld):return jax.jit(lambda sep:kernel(x,y,sep,q,rho,limb_c=ld,absolute_tolerance=1e-3,relative_tolerance=1e-3,return_info=True))
  funs.append(make(x,y,q,rho,ld));inputs['scalar'].append(jnp.asarray(s));inputs['constant_vector'].append(jnp.full(x.shape,s));inputs['tiny_varying_vector'].append(jnp.asarray(s+1e-12*np.linspace(-1,1,len(t))))
 def call(mode):return block([f(s) for f,s in zip(funs,inputs[mode])])
 outputs={m:call(m) for m in inputs};ref=np.concatenate([np.asarray(a.magnification) for a in outputs['scalar']]);comparisons={}
 for mode in inputs:
  value=np.concatenate([np.asarray(a.magnification) for a in outputs[mode]]);comparisons[mode]={'max_scaled_difference':float(np.max(abs(value-ref)/np.maximum(1,abs(ref)))),'integrated':sum(int(np.sum(a.support_required)) for a in outputs[mode])};assert np.isfinite(value).all()
 np.testing.assert_array_equal(np.concatenate([np.asarray(a.magnification) for a in outputs['constant_vector']]),ref)
 assert comparisons['tiny_varying_vector']['max_scaled_difference']<1e-3
 counters=HardwareCounters();samples=[]
 for rep in range(7):
  result={};order=list(inputs)
  if rep%2:order.reverse()
  for mode in order:
   counters.start();start=time.perf_counter();cs=time.process_time();out=call(mode);wall=time.perf_counter()-start;cpu=time.process_time()-cs;counts=counters.stop();assert counts['counter_coverage_valid'];result[mode]={'seconds':wall,'cpu_seconds':cpu,**counts}
  samples.append(result)
 row={'profile':profile,'n':len(ref),'s_perturbation_half_width':1e-12,'scope':'identical static source geometry; public magnification batch kernel, not end-to-end LightCurve','comparisons':comparisons,'samples':samples,'median_seconds':{m:statistics.median(s[m]['seconds'] for s in samples) for m in inputs},'median_cycles':{m:statistics.median(s[m]['cycles'] for s in samples) for m in inputs},'cycle_cost_relative_to_scalar':{m:statistics.median(s[m]['cycles']/s['scalar']['cycles'] for s in samples) for m in inputs}};rows.append(row);print(json.dumps({k:v for k,v in row.items() if k!='samples'}),flush=True)
 (e/'same-geometry.json').write_text(json.dumps(rows,indent=2))
