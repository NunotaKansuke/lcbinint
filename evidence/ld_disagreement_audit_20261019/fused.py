exec(compile(open(__file__.replace('fused.py','sweep.py')).read().split('rows=[]')[0],__file__,'exec'))
rows=[]
for case,indices in selection.items():
 params=json.loads((base/case/'lcbinint/result.json').read_text())['params'];ts=np.load(base/case/'lcbinint/raw.npz')['times'][indices]
 for ld in [0.,.5]:
  for tol in [1e-3,1e-5,1e-7]:
   c=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=tol,finite_source_reltol=tol),limb_darkening=b.LimbDarkening.linear(ld));r=c(ts,params,with_gradient=True);row={'case':case,'indices':indices,'ld':ld,'tol':tol,'values':np.asarray(r.magnifications).tolist(),'value_converged':np.asarray(r.value_converged).tolist(),'gradient_valid':np.asarray(r.gradient_valid).tolist()};rows.append(row);(OUT/'fused.json').write_text(json.dumps(rows,indent=2)+'\n');print(case,ld,tol,row['values'],flush=True)
