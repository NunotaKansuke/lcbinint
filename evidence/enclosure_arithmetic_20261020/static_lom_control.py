from pathlib import Path
import sys,os,json,time,ctypes,hashlib
R=Path.cwd();OUT=R/'evidence/enclosure_arithmetic_20261020';E=R/'evidence/epoch_reuse_20261020/current-profile';mode=sys.argv[1] if len(sys.argv)>1 else 'profile';tag='static-lom-control-'+mode;PACKAGE=E/'package' if mode=='profile' else R/'build-point-selector'
setup=(R/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0].replace("ROOT/'build-point-selector'","PACKAGE").replace("HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]","HERE=E; ROOT=R")
exec(compile(setup,'existing_setup','exec'))
assert Path(lc._native.__file__).is_relative_to(PACKAGE)
labels=json.loads((E/'labels.json').read_text());meter=None
if mode=='profile':
 meter=ctypes.CDLL(lc._native.__file__);meter.stage_ns.restype=ctypes.c_longlong;meter.stage_calls.restype=ctypes.c_longlong;meter.stage_root_policy(int(os.environ.get('ROOT_POLICY','0')))
sys.path.insert(0,str(R/'evidence/orbital_cost_reduction_20261020'));from hardware_counters import HardwareCounters
counters=HardwareCounters()
rows=[];snap={};names=tuple(p);v=jnp.array(list(p.values()))
for orbit in ['static','kepler']:
 for profile in ['uniform','paper_ld']:
  groups={}
  for idx,d in enumerate(info['datasets']):
   ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append((epochs[d['name']],photo[d['name']+'__flux'],photo[d['name']+'__error'],np.full(len(epochs[d['name']]),idx,np.int32)))
  models=[model(ld,orbit=orbit) for ld in sorted(groups)];data=tuple(tuple(jnp.asarray(np.concatenate([row[i] for row in groups[ld]])) for i in range(4)) for ld in sorted(groups));ts=[np.asarray(a[0]) for a in data]
  def native():return [c(t,p) for c,t in zip(models,ts)]
  def geom():return [c.finite_source_geometry(t,p) for c,t in zip(models,ts)]
  def loss(vec):
   params=dict(zip(names,vec));A=jnp.concatenate([c(a[0],params).magnifications for c,a in zip(models,data)]);y=jnp.concatenate([a[1] for a in data]);err=jnp.concatenate([a[2] for a in data]);ids=jnp.concatenate([a[3] for a in data]);w=1/err**2;seg=lambda x:jax.ops.segment_sum(x,ids,num_segments=18)
   wt=seg(w);ab=seg(w*A)/wt;yb=seg(w*y)/wt;ac=A-ab[ids];yc=y-yb[ids];fs=seg(w*ac*yc)/seg(w*ac*ac);fb=yb-fs*ab
   return .5*jnp.sum(((y-fs[ids]*A-fb[ids])/err)**2)
  vg=jax.jit(jax.value_and_grad(loss));lv=jax.jit(loss)
  funcs={'value':native,'native_gradient':lambda:[c(t,p,with_gradient=True) for c,t in zip(models,ts)],'jax_likelihood':lambda:block(lv(v)),'likelihood_gradient':lambda:block(vg(v)),'geometry':geom}
  for kind,f in funcs.items():
   if meter:meter.stage_reset(0)
   out=f();block(out)
   key=orbit+'__'+profile+'__'+kind
   if kind=='geometry':
    for gi,g in enumerate(out):
     for name in ['source_x','source_y','separation']:snap[key+'__'+str(gi)+'__'+name]=np.asarray(getattr(g,name))
   if kind=='value':snap[key]=np.concatenate([a.magnifications for a in out])
   elif kind=='likelihood_gradient':snap[key+'__loss']=np.asarray(out[0]);snap[key+'__gradient']=np.asarray(out[1])
   elif kind=='jax_likelihood':snap[key]=np.asarray(out)
   levels=[0,2] if meter and kind!='geometry' else [0]
   for rep in range(3):
    for level in levels[rep%len(levels):]+levels[:rep%len(levels)]:
     if meter:meter.stage_reset(level)
     counters.start();start=time.perf_counter();cpu=time.process_time();out=f();block(out);elapsed=time.perf_counter()-start;cpu=time.process_time()-cpu
     counts=counters.stop();assert counts['counter_coverage_valid']
     stages={k:{'seconds':meter.stage_ns(i)*1e-9,'calls':meter.stage_calls(i)} for i,k in enumerate(labels)} if meter else {}
     if meter:meter.stage_reset(0)
     row={'orbit':orbit,'ld':profile,'kind':kind,'level':level,'rep':rep,'seconds':elapsed,'cpu_seconds':cpu,'stages':stages,**counts};rows.append(row)
   (OUT/(tag+'-rows.json')).write_text(json.dumps(rows,indent=2));print(orbit,profile,kind,'done',flush=True)
np.savez_compressed(OUT/(tag+'-outputs.npz'),**snap)
(OUT/(tag+'-metadata.json')).write_text(json.dumps({'native':str(lc._native.__file__),'sha256':hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest(),'n':77843,'tolerance':1e-3,'float64':True,'affinity':sorted(os.sched_getaffinity(0)),'thread_budget':1,'compile_warmup_excluded':True},indent=2))
print('COMPLETE',mode,flush=True)
