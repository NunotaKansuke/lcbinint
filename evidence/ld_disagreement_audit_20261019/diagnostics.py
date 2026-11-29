exec(compile(open(__file__.replace('diagnostics.py','sweep.py')).read().split('rows=[]')[0],__file__,'exec'))
rows=[]
for case,indices in selection.items():
 params=json.loads((base/case/'lcbinint/result.json').read_text())['params'];ts=np.load(base/case/'lcbinint/raw.npz')['times'][indices]
 c=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-7,finite_source_reltol=1e-7),limb_darkening=b.LimbDarkening.linear(.5));r=c(ts,params,with_gradient=True,with_diagnostics=True)
 d=r.diagnostics
 row={'case':case,'indices':indices,'value_converged':np.asarray(r.value_converged).tolist(),'stop':np.asarray(d['stop']).tolist(),'gradient_stop':np.asarray(d['gradient_stop']).tolist()};rows.append(row);print(row,flush=True)
(OUT/'diagnostics.json').write_text(json.dumps(rows,indent=2)+'\n')
