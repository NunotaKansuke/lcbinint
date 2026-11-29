from pathlib import Path
import sys,os,types,json,time
os.environ['PYTHONDONTWRITEBYTECODE']='1'
h=Path(__file__).resolve().parent;root=h.parents[1];mode=sys.argv[1]
os.environ['XDG_CACHE_HOME']=str(h/'cache');os.environ['MPLCONFIGDIR']=str(h/'mpl')
p=root/'evidence/library_comparison_rerun_20261018/benchmark.py';code=p.read_text().replace('build-route-unified/lcbinint','build-point-selector/lcbinint')
if mode=='before':
 code=code.replace('_lcbinint_source = ROOT / "python/lcbinint"','_lcbinint_source = ROOT / "evidence/default_api_route_audit_20261019/baseline-package/lcbinint"').replace('build-point-selector/lcbinint','evidence/default_api_route_audit_20261019/baseline-package/lcbinint')
b=types.ModuleType('bench');b.__file__=str(p);exec(compile(code,str(p),'exec'),b.__dict__);np=b.np
rows=[];values={};flags={};base=root/'evidence/paired_ld_api_comparison_20261018_v2/shards'
for folder in sorted(base.iterdir()):
 params=json.loads((folder/'lcbinint/result.json').read_text())['params'];t=np.load(folder/'lcbinint/raw.npz')['times']
 for profile,ld in [('uniform',0.),('linear_ld05',.5)]:
  model=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-3,finite_source_reltol=1e-3),limb_darkening=b.LimbDarkening.linear(ld));model(t,params);samples=[]
  for _ in range(7):
   start=time.perf_counter_ns();r=model(t,params);samples.append((time.perf_counter_ns()-start)/1e6)
  k=folder.name+'__'+profile;values[k]=np.asarray(r.magnifications)
  for field in ['status','value_converged','support_required','support_certified','seed_support_proven','frontier_discovery_completed']:flags[k+'__'+field]=np.asarray(getattr(r,field))
  rows.append({'case':folder.name,'profile':profile,'samples_ms':samples,'median_ms':float(np.median(samples)),'n':len(t)});print(mode,k,rows[-1]['median_ms'],flush=True)
(h/('synthetic-'+mode+'.json')).write_text(json.dumps({'rows':rows,'native_sha256':b.digest(b.lcbinint_native.__file__)},indent=2)+'\n');np.savez_compressed(h/('synthetic-'+mode+'-values.npz'),**values);np.savez_compressed(h/('synthetic-'+mode+'-flags.npz'),**flags)
