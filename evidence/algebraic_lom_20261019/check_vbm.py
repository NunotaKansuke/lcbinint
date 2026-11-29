exec(open('evidence/default_api_route_audit_20261019/run_tests.py').read().split('import pytest')[0])
import numpy as np,json
import VBMicrolensing
import lcbinint as lc
p=dict(t0=.1,u0=.03,tE=1.,alpha=-.08,rho=.003,q=.01,s=1.2,g1=.011,g2=-.005,g3=.009,lom_szs=.7,lom_ar=1.3)
t=np.linspace(-.2,.6,13);v=[np.log(p['s']),np.log(p['q']),p['u0'],p['alpha'],np.log(p['rho']),np.log(p['tE']),p['t0'],0.,0.,p['g1'],p['g2'],p['g3'],p['lom_szs'],p['lom_ar']]
rows=[]
for tol in [1e-7,1e-9,1e-11]:
 vb=VBMicrolensing.VBMicrolensing();vb.SetObjectCoordinates('17:57:38.03 -28:38:28.53');vb.Tol=vb.RelTol=tol;vb.a1=.5
 a=vb.BinaryLightCurveKepler(v,t.tolist());c=lc.LightCurve(orbital_motion='kepler',t_ref=.1,options=lc.Options(coordinates='vbm',tol=tol,reltol=tol),limb_darkening=lc.LimbDarkening.linear(.5));b=c(t,p,with_diagnostics=True);g=c.finite_source_geometry(t,p)
 print('tol',tol,'vb',a[0],'lc',b.magnifications.tolist(),'methods',b.finite_source_method_name,'geom',np.max(abs(np.asarray(a[3])-g.separation)),flush=True)
 direct=[vb.BinaryMagDark(float(s),p['q'],float(x),float(y),p['rho'],.5) for s,x,y in zip(a[3],a[1],a[2])]
 rows.append({'tol':tol,'vbm':a[0],'lc':b.magnifications.tolist(),'vbm_dark':direct,'max_rel':float(np.max(abs(np.asarray(a[0])-b.magnifications)/b.magnifications))})
Path('evidence/algebraic_lom_20261019/vbm-check.json').write_text(json.dumps(rows,indent=2))
