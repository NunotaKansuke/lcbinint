from pathlib import Path
import json,statistics as st,numpy as np,hashlib,subprocess
E=Path(__file__).resolve().parent;R=E.parents[1]
r=json.loads((E/'detailed-rows.json').read_text())
groups={'image_roots':['point_impl','cold_roots','warm_predict','warm_polish','warm_validate','point_safety','point_images'],'selector_safety':['finite_selector','safety_evaluation','topology_clearance','disk_clearance','hex_value'],'support':['support_seeds','radial_plan','local_seeds','exact_seeds'],'radial_geometry_retries':['radial_value','radial_gradient'],'quadrature_and_replay':['value_quadrature','gradient_quadrature','gradient_replay'],'local_jacobian':['local_jacobian_driver','point_jacobian','multipole_jacobian'],'smooth_disk':['smooth_disk'],'deep_driver':['deep_driver']}
summary={'stages':[],'overhead':[],'checks':{},'order':{},'paired':[]}
for orbit in ['static','kepler']:
 for ld in ['uniform','paper_ld']:
  for kind in ['value','jax_likelihood','likelihood_gradient']:
   a=[x for x in r if x['orbit']==orbit and x['ld']==ld and x['kind']==kind and x['level']==2]
   z={'orbit':orbit,'ld':ld,'kind':kind,'median_seconds':st.median(x['seconds'] for x in a),'group_percent':{g:st.median(sum(x['stages'][k]['seconds'] for k in ks)/x['seconds']*100 for x in a) for g,ks in groups.items()},'stage_percent':{k:st.median(x['stages'][k]['seconds']/x['seconds']*100 for x in a) for k in a[0]['stages']},'calls':{k:a[0]['stages'][k]['calls'] for k in a[0]['stages']}}
   z['group_percent']['outside_scopes']=st.median((x['seconds']-sum(v['seconds'] for v in x['stages'].values()))/x['seconds']*100 for x in a);summary['stages'].append(z)
   b=[x for x in r if x['orbit']==orbit and x['ld']==ld and x['kind']==kind]
   summary['overhead'].append({'orbit':orbit,'ld':ld,'kind':kind,'paired_enabled_disabled_ratio':st.median(next(x['seconds'] for x in b if x['rep']==i and x['level']==2)/next(x['seconds'] for x in b if x['rep']==i and x['level']==0) for i in range(5))})
base=np.load(E/'baseline-outputs.npz');detail=np.load(E/'detailed-outputs.npz');cold=np.load(E/'cold-outputs.npz')
summary['checks']['baseline_profile_arrays_bit_identical']=all(np.array_equal(base[k],detail[k]) for k in base.files);summary['checks']['baseline_array_count']=len(base.files)
summary['checks']['cold_max_scaled_difference']={k:float(np.max(np.abs(detail[k]-cold[k])/np.maximum(np.abs(detail[k]),1))) for k in detail.files if not '__geometry__' in k}
summary['checks']['all_outputs_finite']=all(np.isfinite(a[k]).all() for a in [base,detail,cold] for k in a.files)
h=json.loads((E/'source-hashes.json').read_text());summary['checks']['production_sources_unchanged']=all(hashlib.sha256((R/k).read_bytes()).hexdigest()==v for k,v in h.items())
for orbit in ['static','kepler']:
 for ld in ['uniform','paper_ld']:
  vals=[]
  for group in range(1 if ld=='uniform' else 3):
   k=orbit+'__'+ld+'__geometry__'+str(group)+'__';x=detail[k+'source_x'];y=detail[k+'source_y'];s=detail[k+'separation'];order=np.argsort(s,kind='stable');d=np.hypot(np.diff(x[order]),np.diff(y[order]));vals.extend(d)
  vals=np.asarray(vals);summary['order'][orbit+'__'+ld]={'adjacent_source_distance_quantiles':np.quantile(vals,[.5,.9,.99,1]).tolist(),'larger_than_predictor_limit':int(np.sum(vals>.25)),'adjacent_pairs':len(vals)}
pairs=json.loads((E/'paired-rows.json').read_text())
for ld in ['uniform','paper_ld']:
 for kind in ['value','likelihood_gradient']:
  a=[x for x in pairs if x['ld']==ld and x['kind']==kind];result={'ld':ld,'kind':kind,'pairs':7}
  for metric in ['seconds','cpu_seconds','cycles','instructions']:
   result[metric+'_warm_cold_ratio']=st.median(next(x[metric] for x in a if x['rep']==i and x['policy']==0)/next(x[metric] for x in a if x['rep']==i and x['policy']==1) for i in range(7))
  result['counter_coverage_valid']=all(x['counter_coverage_valid'] for x in a);result['max_counter_scale']=max(x['counter_max_scale'] for x in a);summary['paired'].append(result)
summary['head']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip();summary['branch']=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip()
(E/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
assert summary['checks']['baseline_profile_arrays_bit_identical'] and summary['checks']['production_sources_unchanged'] and summary['checks']['all_outputs_finite']
assert max(summary['checks']['cold_max_scaled_difference'].values())<1e-6
print(json.dumps(summary['paired'],indent=2));print('CHECKS PASSED')
