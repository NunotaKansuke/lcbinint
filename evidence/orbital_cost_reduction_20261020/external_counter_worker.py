from pathlib import Path
import os,sys,json,time,hashlib
root=Path.cwd();e=root/'evidence/orbital_cost_reduction_20261020';mode=sys.argv[1]
setup=(root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0]
exec(compile(setup,'setup','exec'))
for path in [root/'evidence/library_comparison_20261016/vbm561',Path('/rogue1_8/nunota/moasarc-ecosystem/integration/autodiff-vbm/src')]:sys.path.insert(0,str(path))
from VBMicrolensing import VBMicrolensing
from autodiff_vbm import AutodiffVBM
import autodiff_vbm._autodiff_vbm_native as ad_native
v=jnp.asarray(info['vbm_vector']);registry={};snapshots={}
for orbit in ['static','kepler']:
 for profile in ['uniform','paper_ld']:
  groups={}
  for idx,d in enumerate(info['datasets']):
   ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append((epochs[d['name']],photo[d['name']+'__flux'],photo[d['name']+'__error'],np.full(len(epochs[d['name']]),idx,np.int32)))
  data=tuple(tuple(jnp.asarray(np.concatenate([row[i] for row in groups[ld]])) for i in range(4)) for ld in sorted(groups));models=[]
  for ld in sorted(groups):
   c=VBMicrolensing() if mode=='vbm' else AutodiffVBM();c.SetObjectCoordinates(info['sky']['coordinates']);c.Tol=c.RelTol=1e-3
   if mode=='vbm':c.a1=ld;c.a2=0.
   models.append(c)
  ts=[np.asarray(a[0]) for a in data];models=tuple(models);lds=tuple(sorted(groups))
  def make_calls(models,data,lds,ts,orbit):
   method='BinaryLightCurveKepler' if orbit=='kepler' else 'BinaryLightCurveParallax'
   if mode=='vbm':
    def forward():return [getattr(c,method)(list(info['vbm_vector']),t)[0] for c,t in zip(models,ts)]
    forward();return forward,None
   def mags(v):return [getattr(c,method)(v,a[0],a1=ld or None)[0] for c,a,ld in zip(models,data,lds)]
   def loss(v):
    A=jnp.concatenate(mags(v));y=jnp.concatenate([a[1] for a in data]);err=jnp.concatenate([a[2] for a in data]);ids=jnp.concatenate([a[3] for a in data]);w=1/err**2
    seg=lambda z:jax.ops.segment_sum(z,ids,num_segments=18)
    wt=seg(w);ab=seg(w*A)/wt;yb=seg(w*y)/wt;ac=A-ab[ids];yc=y-yb[ids];fs=seg(w*ac*yc)/seg(w*ac*ac);fb=yb-fs*ab
    return .5*jnp.sum(((y-fs[ids]*A-fb[ids])/err)**2)
   fw=jax.jit(mags);vg=jax.jit(jax.value_and_grad(loss));block(fw(v));block(vg(v));return fw,vg
  registry[orbit,profile]=make_calls(models,data,lds,ts,orbit)
  fw,vg=registry[orbit,profile];values=fw() if mode=='vbm' else block(fw(v))
  for i,a in enumerate(values):snapshots[orbit+'__'+profile+'__'+str(i)+'__mu']=np.asarray(a)
np.savez_compressed(e/(mode+'-counter-values.npz'),**snapshots)
from hardware_counters import HardwareCounters
counters=HardwareCounters()
print(json.dumps({'ready':True,'mode':mode,'ad_native_sha256':hashlib.sha256(Path(ad_native.__file__).read_bytes()).hexdigest(),'vbm_module':__import__('VBMicrolensing').__file__}),flush=True)
for line in sys.stdin:
 cmd=json.loads(line)
 if cmd.get('stop'):break
 fw,vg=registry[cmd['orbit'],cmd['profile']];active_v=v.at[1].add(jnp.log1p(1e-4*(1+cmd['rep']%7))) if cmd['kind']=='changing_q' else v;block(active_v);counters.start();start=time.perf_counter();cs=time.process_time()
 out=fw() if mode=='vbm' else block(fw(active_v) if cmd['kind']=='value' else vg(active_v))
 wall=time.perf_counter()-start;cpu=time.process_time()-cs;counts=counters.stop();assert counts['counter_coverage_valid'];print(json.dumps({'seconds':wall,'cpu_seconds':cpu,**counts}),flush=True)
