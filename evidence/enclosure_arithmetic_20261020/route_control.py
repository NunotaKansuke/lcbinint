from pathlib import Path
R=Path.cwd();E=R/'evidence/enclosure_arithmetic_20261020'
exec(compile((R/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
t=np.concatenate([epochs[d['name']] for d in info['datasets']]);c=model(0.);out=c(t,p,with_diagnostics=True);mask=np.flatnonzero(out.diagnostics['finite_source_method']==7);geo=c.finite_source_geometry(t[mask],p)
single=lc.LightCurve(orbital_motion='static',parallax=False,options=lc.Options(coordinates='vbm',tol=1e-3,reltol=1e-3),limb_darkening=lc.LimbDarkening.linear(0.))
rows=[]
for k,i in enumerate(mask):
 x=float(geo.source_x[k]);y=float(geo.source_y[k]);s=float(geo.separation[k]);params={'t0':-x,'u0':y,'tE':1.,'alpha':0.,'rho':p['rho'],'q':p['q'],'s':s}
 check=single.finite_source_geometry([0.],params);print('GEOMETRY',x,y,float(check.source_x[0]),float(check.source_y[0]),flush=True) if k==0 else None;assert abs(float(check.source_x[0])-x)<1e-13 and abs(float(check.source_y[0])-y)<1e-13
 result=single([0.],params,with_diagnostics=True);method=int(result.diagnostics['finite_source_method'][0]);a=float(out.magnifications[i]);b=float(result.magnifications[0]);rows.append({'index':int(i),'time':float(t[i]),'s':s,'x':x,'y':y,'dynamic_method':7,'frozen_geometry_method':method,'dynamic_value':a,'frozen_geometry_value':b,'scaled_value_difference':abs(a-b)/max(1.,abs(a))})
 if k%50==0:print(k,len(mask),flush=True);(E/'route-control-progress.json').write_text(json.dumps(rows,indent=2))
(E/'route-control.json').write_text(json.dumps({'scope':'same per-epoch geometry through ordinary static LightCurve, value-only diagnostic; not a speed comparison or gradient acceptance','rows':rows},indent=2))
print('COMPLETE',len(rows),flush=True)
