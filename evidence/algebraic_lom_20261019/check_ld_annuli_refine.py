exec(open('evidence/default_api_route_audit_20261019/run_tests.py').read().split('import pytest')[0])
import numpy as np,json
import VBMicrolensing
vb=VBMicrolensing.VBMicrolensing();vb.SetObjectCoordinates('17:57:38.03 -28:38:28.53');vb.Tol=vb.RelTol=1e-10;vb.a1=.5
p=dict(t0=.1,u0=.03,tE=1.,alpha=-.08,rho=.003,q=.01,s=1.2,g1=.011,g2=-.005,g3=.009,lom_szs=.7,lom_ar=1.3)
v=[np.log(p['s']),np.log(p['q']),p['u0'],p['alpha'],np.log(p['rho']),np.log(p['tE']),p['t0'],0.,0.,p['g1'],p['g2'],p['g3'],p['lom_szs'],p['lom_ar']]
t=np.linspace(-.2,.6,13);r=vb.BinaryLightCurveKepler(v,t.tolist());rows=[]
for n in [1024]:
 z,w=np.polynomial.legendre.leggauss(n);mu=(z+1)/2;w=w/2;values=[]
 for s,x,y in zip(r[3],r[1],r[2]):
  a=vb.BinaryMag(float(s),p['q'],float(x),float(y),p['rho'],1e-10)
  inside=[vb.BinaryMag(float(s),p['q'],float(x),float(y),float(p['rho']*np.sqrt(1-u*u)),1e-10) for u in mu]
  values.append(float((.5*a+.5*np.sum(w*(1-mu*mu)*inside))/(1-.5/3)))
 rows.append({'n':n,'values':values});print(rows[-1],flush=True)
 Path('evidence/algebraic_lom_20261019/ld-annuli-refine.json').write_text(json.dumps(rows,indent=2))
