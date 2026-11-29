from pathlib import Path
import sys,types,os,json,time
os.environ['PYTHONDONTWRITEBYTECODE']='1'
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
mode=sys.argv[1];build={'before':'build-route-unified','after':'build-point-selector','ad':'build-route-unified'}[mode]
os.environ['XDG_CACHE_HOME']=str(HERE/'cache');os.environ['MPLCONFIGDIR']=str(HERE/'mpl')
p=ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py'
s=p.read_text().replace('_lcbinint_build = ROOT / "build-route-unified/lcbinint"',f'_lcbinint_build = ROOT / "{build}/lcbinint"')
b=types.ModuleType('bench');b.__file__=str(p);exec(compile(s,str(p),'exec'),b.__dict__)
np,jax,jnp=b.np,b.jax,b.jnp
from lcbinint_jax.cpp_backend import binary_algebraic_boundary_batch_ffi as lc_mag
info=json.loads((ROOT/'evidence/kb230598_no_lom_api_20261018/inputs.json').read_text());p=info['params'];epochs=np.load(info['epochs_path']);rows=[];values={}
c=b.AutodiffVBM();c.SetObjectCoordinates(info['sky']['coordinates']);c.Tol=c.RelTol=1e-3
coeff={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025}
for d in info['datasets']:
 t=jnp.asarray(epochs[d['name']]); functions={};data={}
 for profile,ld in [('uniform',0.),('paper_ld',coeff[d['band']])]:
  def ev(t,ld=ld):
   if mode=='ad':return c.BinaryLightCurveParallax(jnp.asarray(info['vbm_vector']),t,a1=ld or None)[0]
   _,x,y=c.BinaryLightCurveParallax(jnp.asarray(info['vbm_vector']),t,a1=None)
   return lc_mag(x,y,p['s'],p['q'],p['rho'],limb_c=ld,absolute_tolerance=1e-3,relative_tolerance=1e-3,return_info=True)
  f=jax.jit(ev);b.block_tree(f(t)); functions[profile]=f;data[profile]=[]
 for rep in range(11):
  for profile in (['uniform','paper_ld'] if rep%2==0 else ['paper_ld','uniform']):
   st=time.perf_counter_ns();r=functions[profile](t);b.block_tree(r);data[profile].append((time.perf_counter_ns()-st)/1e6)
 for profile in data:
  r=functions[profile](t);b.block_tree(r);key=d['name']+'__'+profile
  if mode=='ad':values[key+'__magnification']=np.asarray(r)
  else:
   for field in r._fields:values[key+'__'+field]=np.asarray(getattr(r,field))
  row={'dataset':d['name'],'profile':profile,'n':len(t),'samples_ms':data[profile],'median_ms':float(np.median(data[profile]))};rows.append(row);print(mode,key,row['median_ms'],flush=True)
 jax.clear_caches()
np.savez_compressed(HERE/(mode+'.npz'),**values)
(HERE/(mode+'.json')).write_text(json.dumps({'mode':mode,'native_path':b.lcbinint_native.__file__,'native_sha256':b.digest(b.lcbinint_native.__file__),'affinity':sorted(os.sched_getaffinity(0)),'rows':rows},indent=2)+'\n')
