from pathlib import Path
import importlib.util,json,hashlib
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('worker',ROOT/'evidence/paired_ld_api_comparison_20261018_v2/worker.py');w=importlib.util.module_from_spec(s);s.loader.exec_module(w);b=w.b;np=b.np
base=ROOT/'evidence/paired_ld_api_comparison_20261018_v2/shards';rows=[]
for folder in sorted(base.iterdir()):
 params=json.loads((folder/'lcbinint/result.json').read_text())['params'];raw=np.load(folder/'lcbinint/raw.npz');times=raw['times']
 for profile,ld in [('uniform',0.),('linear_ld05',.5)]:
  c=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-3,finite_source_reltol=1e-3),limb_darkening=b.LimbDarkening.linear(ld))
  for mode in ['value','gradient']:
   r=c(times,params,with_gradient=mode=='gradient');a=w.decode('lcbinint',mode,r,params);suffix=profile+'__'+mode
   np.testing.assert_allclose(a['value'],raw['value__'+suffix],rtol=1e-12,atol=1e-12)
   if mode=='gradient':
    np.testing.assert_allclose(a['gradient'],raw['gradient__'+suffix],rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(a['gradient_valid'],raw['gradient_valid__'+suffix])
   np.testing.assert_array_equal(r.value_converged,raw['value_converged__'+suffix]);np.testing.assert_array_equal(r.support_certified,raw['support_certified__'+suffix])
   statuses={str(k):int(v) for k,v in zip(*np.unique(r.status_names,return_counts=True))}
   rows.append({'case':folder.name,'profile':profile,'mode':mode,'statuses':statuses})
(OUT/'parity.json').write_text(json.dumps({'numeric_and_validity_parity':True,'conditions':len(rows),'native_sha256':b.digest(b.lcbinint_native.__file__),'rows':rows},indent=2)+'\n');print('parity passed',len(rows),'conditions',flush=True)
