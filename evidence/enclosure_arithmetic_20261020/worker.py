from pathlib import Path
import sys,os,json,time,hashlib
root=Path.cwd();e=root/'evidence/enclosure_arithmetic_20261020';mode=sys.argv[1];PACKAGE=(root/'evidence/enclosure_arithmetic_20261020/baseline-native' if mode=='baseline' else root/'build-point-selector')
setup=(root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0].replace("ROOT/'build-point-selector'","PACKAGE")
exec(compile(setup,'setup','exec'))
vector=jnp.array(list(p.values()));names=tuple(p);snapshots={};loss_checks={}
def prepare(orbit,profile):
 groups={}
 for idx,d in enumerate(info['datasets']):
  ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append((epochs[d['name']],photo[d['name']+'__flux'],photo[d['name']+'__error'],np.full(len(epochs[d['name']]),idx,np.int32)))
 models=[model(ld,orbit=orbit) for ld in sorted(groups)];data=tuple(tuple(jnp.asarray(np.concatenate([row[i] for row in groups[ld]])) for i in range(4)) for ld in sorted(groups));ts=[np.asarray(a[0]) for a in data]
 def native(gradient=False):return [c(t,p,with_gradient=gradient) for c,t in zip(models,ts)]
 def loss(v):
  params=dict(zip(names,v));A=jnp.concatenate([c(a[0],params).magnifications for c,a in zip(models,data)]);y=jnp.concatenate([a[1] for a in data]);err=jnp.concatenate([a[2] for a in data]);ids=jnp.concatenate([a[3] for a in data]);w=1/err**2
  seg=lambda x:jax.ops.segment_sum(x,ids,num_segments=18)
  wt=seg(w);ab=seg(w*A)/wt;yb=seg(w*y)/wt;ac=A-ab[ids];yc=y-yb[ids];fs=seg(w*ac*yc)/seg(w*ac*ac);fb=yb-fs*ab
  return .5*jnp.sum(((y-fs[ids]*A-fb[ids])/err)**2)
 vg=jax.jit(jax.value_and_grad(loss));loss_value,loss_gradient=block(vg(vector));assert np.isfinite(np.asarray(loss_value)).all() and np.isfinite(np.asarray(loss_gradient)).all();loss_checks[orbit+'__'+profile]={'value':float(loss_value),'gradient':np.asarray(loss_gradient).tolist()};values=native();derivatives=native(True)
 for i,(val,deriv) in enumerate(zip(values,derivatives)):
  key=orbit+'__'+profile+'__'+str(i);snapshots[key+'__mu']=np.asarray(val.magnifications);snapshots[key+'__gradient_mu']=np.asarray(deriv.magnifications);snapshots[key+'__jacobian']=np.asarray(deriv.gradients)
 variants=[block(vector.at[names.index('q')].multiply(1+1e-4*k)) for k in range(1,8)]
 return native,vg,variants
registry={(o,pf):prepare(o,pf) for o in ['static','kepler'] for pf in ['uniform','paper_ld']}
np.savez_compressed(e/(mode+'-phase2-values.npz'),**snapshots)
(e/(mode+'-likelihood.json')).write_text(json.dumps(loss_checks,indent=2)+'\n')
sys.path.insert(0,str(root/'evidence/orbital_cost_reduction_20261020'))
from hardware_counters import HardwareCounters
counters=HardwareCounters()
print(json.dumps({'ready':True,'native_sha256':hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest()}),flush=True)
for line in sys.stdin:
 cmd=json.loads(line)
 if cmd.get('stop'):break
 native,vg,variants=registry[cmd['orbit'],cmd['profile']];kind=cmd['kind'];v=variants[cmd['rep']%7] if kind=='changing_q' else vector
 counters.start();start=time.perf_counter();cs=time.process_time()
 if kind=='value':out=native()
 elif kind=='full_jacobian':out=native(True)
 else:out=block(vg(v))
 wall=time.perf_counter()-start;cpu=time.process_time()-cs
 counts=counters.stop();assert counts['counter_coverage_valid'];print(json.dumps({'seconds':wall,'cpu_seconds':cpu,**counts}),flush=True)
