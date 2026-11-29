exec(open('evidence/default_api_route_audit_20261019/run_tests.py').read().split('import pytest')[0])
import numpy as np,json
import VBMicrolensing
import lcbinint as lc
p=dict(t0=.1,u0=.03,tE=1.,alpha=-.08,rho=.003,q=.01,s=1.2,g1=.011,g2=-.005,g3=.009,lom_szs=.7,lom_ar=1.3)
t=np.array([-.2,.13333333333333336]);v=[np.log(p['s']),np.log(p['q']),p['u0'],p['alpha'],np.log(p['rho']),np.log(p['tE']),p['t0'],0.,0.,p['g1'],p['g2'],p['g3'],p['lom_szs'],p['lom_ar']]
vb=VBMicrolensing.VBMicrolensing();vb.SetObjectCoordinates('17:57:38.03 -28:38:28.53');vb.Tol=vb.RelTol=1e-11;vb.a1=.5
ref=vb.BinaryLightCurveKepler(v,t.tolist());rows=[]
for n in [16,32,64]:
 z,w=np.polynomial.legendre.leggauss(n);theta=(z+1)*np.pi/4;w=w*np.pi/4;phi=2*np.pi*np.arange(4*n)/(4*n);out=[]
 for s,x,y in zip(ref[3],ref[1],ref[2]):
  radial=[]
  for th in theta:
   r=p['rho']*np.sin(th);a=[vb.BinaryMag0(float(s),p['q'],float(x+r*np.cos(ph)),float(y+r*np.sin(ph))) for ph in phi];radial.append(np.mean(a))
  out.append(float(np.sum(w*np.sin(2*theta)*(1-.5+.5*np.cos(theta))*radial)/(1-.5/3)))
 rows.append({'radial_nodes':n,'angular_nodes':4*n,'reference':out});print(rows[-1],flush=True)
c=lc.LightCurve(orbital_motion='kepler',t_ref=.1,options=lc.Options(coordinates='vbm',tol=1e-11,reltol=1e-11),limb_darkening=lc.LimbDarkening.linear(.5));a=c(t,p)
result={'rows':rows,'lc':a.magnifications.tolist(),'vbm_full':ref[0],'vbm_dark':[vb.BinaryMagDark(float(s),p['q'],float(x),float(y),p['rho'],1e-11) for s,x,y in zip(ref[3],ref[1],ref[2])]}
Path('evidence/algebraic_lom_20261019/ld-independent.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
