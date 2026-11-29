from pathlib import Path
import os,json,importlib.util
os.environ['PYTHONDONTWRITEBYTECODE']='1'
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
os.environ['XDG_CACHE_HOME']=str(OUT/'cache');os.environ['MPLCONFIGDIR']=str(OUT/'mpl')
s=importlib.util.spec_from_file_location('bench',ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py');b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
from lcbinint.algebraic_boundary import lightcurve_value
np=b.np;base=ROOT/'evidence/paired_ld_api_comparison_20261018_v2/shards';rows=[]
for case in sorted(base.iterdir()):
 p=json.loads((case/'lcbinint/result.json').read_text())['params'];times=np.load(case/'lcbinint/raw.npz')['times']
 for ld in [0.,.5]:
  c=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-3,finite_source_reltol=1e-3),limb_darkening=b.LimbDarkening.linear(ld))
  for grad in [False,True]:
   r=lightcurve_value(c,times,p,with_gradient=grad);arrays={k:np.asarray(r[k]) for k in ['mu','finite_source_method','value_converged','fully_converged','support_certified','seed_support_proven','frontier_discovery_completed','stop','center_image_count','augmented_seed_count']};tag='gradient' if grad else 'value';profile='uniform' if ld==0 else 'linear_ld05';mask=arrays['finite_source_method']==7
   path=OUT/case.name;path.mkdir(exist_ok=True);np.savez_compressed(path/(profile+'_'+tag+'.npz'),times=times,**arrays)
   row={'case':case.name,'ld':ld,'mode':tag,'n':len(times),'integrated':int(mask.sum())}
   for key in ['value_converged','fully_converged','support_certified','seed_support_proven','frontier_discovery_completed']:row[key]=int(arrays[key][mask].sum())
   row['stop_counts']={str(k):int(n) for k,n in zip(*np.unique(arrays['stop'][mask],return_counts=True))};rows.append(row);(OUT/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(row,flush=True)
(OUT/'provenance.json').write_text(json.dumps({'native_sha256':b.digest(b.lcbinint_native.__file__),'script_sha256':b.digest(__file__)},indent=2)+'\n')
