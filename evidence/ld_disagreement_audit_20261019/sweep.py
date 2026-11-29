from pathlib import Path
import os,sys,json,importlib.util,time
os.environ['PYTHONDONTWRITEBYTECODE']='1'
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(OUT/'mpl');os.environ['XDG_CACHE_HOME']=str(OUT/'cache')
spec=importlib.util.spec_from_file_location('bench',ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
np=b.np
base=ROOT/'evidence/paired_ld_api_comparison_20261018_v2/shards'
selection={'broad_source_uniform':[75,132,200,268,325,326],'large_source_uniform':[200,378,400],'near_limb_contact_117':[7,8,14,17,20]}
rows=[]
for case,indices in selection.items():
 params=json.loads((base/case/'lcbinint/result.json').read_text())['params'];ts=np.load(base/case/'lcbinint/raw.npz')['times'][indices];v=b.parameter_vector(params)
 for ld in [0.,.5]:
  for tol in [1e-3,1e-5,1e-7]:
   for lib in ['lcbinint','vbm','autodiff_vbm']:
    start=time.monotonic()
    if lib=='lcbinint':
     c=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=tol,finite_source_reltol=tol),limb_darkening=b.LimbDarkening.linear(ld));r=c(ts,params,with_gradient=False);values=np.asarray(r.magnifications);extra={'value_converged':np.asarray(r.value_converged).tolist(),'status':np.asarray(r.status).tolist()}
    elif lib=='vbm':
     c=b.VBM();c.Tol=c.RelTol=tol;c.a1=ld;c.a2=0.;values=np.asarray(c.BinaryLightCurve(v.tolist(),ts)[0]);extra={}
    else:
     c=b.AutodiffVBM();c.Tol=c.RelTol=tol;r=c.BinaryLightCurve(b.jnp.asarray(v),b.jnp.asarray(ts),a1=ld or None)[0];b.block_tree(r);values=np.asarray(r);extra={}
    row={'case':case,'indices':indices,'times':ts.tolist(),'params':params,'ld':ld,'tol':tol,'library':lib,'values':values.tolist(),'seconds':time.monotonic()-start,**extra};rows.append(row)
    (OUT/'sweep.json').write_text(json.dumps(rows,indent=2)+'\n');print(case,ld,tol,lib,values.tolist(),'sec',round(row['seconds'],3),flush=True)
(OUT/'provenance.json').write_text(json.dumps({'native_lc':b.digest(b.lcbinint_native.__file__),'native_ad':b.digest(b.autodiff_vbm_native.__file__),'script':b.digest(__file__),'base_helper':b.digest(ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py')},indent=2)+'\n')
