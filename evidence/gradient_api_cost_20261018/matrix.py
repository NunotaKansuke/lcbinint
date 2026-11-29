from pathlib import Path
import runpy,json,time,statistics
x=runpy.run_path(str(Path(__file__).with_name('profile.py')))
np,lc=x['np'],x['lc'];rows=[]
for name,p,t,limb,tol in [
 ('notebook_1e-4',x['p'],x['t'],.5,1e-4),
 ('notebook_1e-3',x['p'],x['t'],.5,1e-3),
 ('notebook_uniform',x['p'],x['t'],0.,1e-4),
 ('previous_crossing_ld',dict(t0=0.,u0=.03,tE=1.,alpha=-.08,rho=.003,q=.01,s=1.2),np.linspace(-.2,.8,101),.5,1e-3)]:
 model=lc.LightCurve(options=lc.Options(coordinates='vbm',nbin='auto',finite_source_tol=tol,finite_source_reltol=tol,finite_source_backend='algebraic_boundary'),limb_darkening=lc.LimbDarkening.linear(limb))
 samples={False:[],True:[]};result={}
 for rep in range(5):
  for g in ((False,True) if rep%2==0 else (True,False)):
   start=time.perf_counter();v=model(t,p,with_gradient=g,with_diagnostics=True);ms=(time.perf_counter()-start)*1e3
   d=v.diagnostics;methods=np.asarray(d['finite_source_method_name']);sec=np.asarray(d['seconds'])*1e3
   samples[g].append(dict(ms=ms,integral_ms=float(sec[methods=='algebraic_boundary'].sum()),smooth_ms=float(sec[methods!='algebraic_boundary'].sum()),nodes=int(np.asarray(d['node_evaluations'])[methods=='algebraic_boundary'].sum())))
   result[g]=v
 row=dict(name=name,params=p,n=len(t),limb=limb,tolerance=tol,stats={})
 for g in (False,True):row['stats'][str(g)]={k:statistics.median(s[k] for s in samples[g]) for k in samples[g][0]}
 row['ratio']=row['stats']['True']['ms']/row['stats']['False']['ms'];row['integral_ratio']=row['stats']['True']['integral_ms']/row['stats']['False']['integral_ms']
 rows.append(row);print(name, row['ratio'],row['integral_ratio'])
Path(__file__).with_name('matrix.json').write_text(json.dumps(rows,indent=2)+'\n')
