from pathlib import Path
import sys,os,types,json,time,hashlib
os.environ['PYTHONDONTWRITEBYTECODE']='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['XDG_CACHE_HOME']=str(HERE/'cache');os.environ['MPLCONFIGDIR']=str(HERE/'mpl')
mode=sys.argv[1];p=ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py';code=p.read_text().replace('build-route-unified/lcbinint','build-point-selector/lcbinint')
b=types.ModuleType('bench');b.__file__=str(p);exec(compile(code,str(p),'exec'),b.__dict__)
np,jax,jnp=b.np,b.jax,b.jnp
info=json.loads((ROOT/'evidence/kb230598_no_lom_api_20261018/inputs.json').read_text());epochs=np.load(info['epochs_path']);params={k:info['params'][k] for k in ['t0','u0','tE','alpha','rho','q','s']};coeff={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025};rows=[];values={};flags={}
for d in info['datasets']:
 t=np.asarray(epochs[d['name']]); jt=jnp.asarray(t);calls={};curves={}
 for profile,ld in [('uniform',0.),('paper_ld',coeff[d['band']])]:
  model=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-3,finite_source_reltol=1e-3),limb_darkening=b.LimbDarkening.linear(ld));curves[profile]=model
  assert model.options.finite_source_backend=='algebraic_boundary'
  calls[(profile,'ordinary')]=lambda m=model:m(t,params)
  calls[(profile,'diagnostics')]=lambda m=model:m(t,params,with_diagnostics=True)
  f=jax.jit(lambda times,m=model:m(times,params))
  calls[(profile,'jit')]=lambda f=f:f(jt)
 for f in calls.values(): b.block_tree(f())
 samples={k:[] for k in calls}
 for rep in range(9):
  order=list(calls);order=order if rep%2==0 else order[::-1]
  for key in order:
   start=time.perf_counter_ns();r=calls[key]();b.block_tree(r);samples[key].append((time.perf_counter_ns()-start)/1e6)
 for (profile,route),f in calls.items():
  r=f();b.block_tree(r);key=d['name']+'__'+profile+'__'+route;values[key]=np.asarray(r.magnifications)
  flags[key+'__status']=np.asarray(r.status);flags[key+'__value_converged']=np.asarray(r.value_converged);flags[key+'__support_required']=np.asarray(r.support_required);flags[key+'__support_certified']=np.asarray(r.support_certified)
  row={'dataset':d['name'],'profile':profile,'route':route,'n':len(t),'samples_ms':samples[(profile,route)],'median_ms':float(np.median(samples[(profile,route)]))};rows.append(row);print(mode,key,row['median_ms'],flush=True)
 np.savez_compressed(HERE/(mode+'-values.npz'),**values);np.savez_compressed(HERE/(mode+'-flags.npz'),**flags)
 (HERE/(mode+'.json')).write_text(json.dumps({'rows':rows,'native_path':b.lcbinint_native.__file__,'native_sha256':b.digest(b.lcbinint_native.__file__),'affinity':sorted(os.sched_getaffinity(0)),'params':params,'physics':'static binary, no parallax or LOM; real observation epochs','repetitions':9},indent=2)+'\n');jax.clear_caches()
