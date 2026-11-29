"""Independent local image area: analytic boundary turns and fixed quadrature."""
import math,json,os
from pathlib import Path
import numpy as np
from scipy.optimize import root,newton
from .probe_build import activate

def image_area(r,x,y,n=16):
 s=r['s'];m1=1/(1+r['q']);m2=r['q']*m1;rho=r['rho'];z=complex(x,y);k=m1/(z-s)**2+m2/z**2;J=1-abs(k)**2
 ey=rho*abs(1+k)/abs(J);ex=rho/abs(1+k);covxy=2*k.imag/(J*J)
 def v(x,y):
  z=complex(x,y);f=z-m1/(z.conjugate()-s)-m2/z.conjugate()-s*m1-complex(r['x'],r['y']);k=m1/(z-s)**2+m2/z**2;kp=-2*m1/(z-s)**3-2*m2/z**3;fx=1+k.conjugate();fy=1j*(1-k.conjugate())
  return np.array([abs(f)**2-rho*rho,2*(f.conjugate()*fx).real,2*(f.conjugate()*fy).real,2*(abs(fx)**2+(f.conjugate()*kp.conjugate()).real),2*((fy.conjugate()*fx)+(f.conjugate()*(-1j*kp.conjugate()))).real])
 turns=[]
 for sign in (-1,1):
  seed=[x+sign*rho*rho*covxy/ey,y+sign*ey]
  sol=root(lambda p:v(*p)[:2],seed,jac=lambda p:np.array([[v(*p)[1],v(*p)[2]],[v(*p)[3],v(*p)[4]]]),tol=1e-11)
  assert np.linalg.norm(v(*sol.x)[:2])<1e-10
  turns.append(sol.x)
 ya,yb=turns[0][1],turns[1][1];mid=.5*(ya+yb);half=.5*(yb-ya);nodes,weights=np.polynomial.legendre.leggauss(n);area=0
 for node,weight in zip(nodes,weights):
  theta=node*math.pi/2;py=mid+half*math.sin(theta);cx=turns[0][0]+(turns[1][0]-turns[0][0])*(py-ya)/(yb-ya)
  roots=[newton(lambda px:v(px,py)[0],cx+sign*ex*math.cos(theta),fprime=lambda px:v(px,py)[1],tol=1e-15,maxiter=30) for sign in (-1,1)]
  assert roots[1]>roots[0]
  area+=weight*(roots[1]-roots[0])*half*math.cos(theta)*math.pi/2
 return area,dict(turns=[list(t) for t in turns],ey=ey,ex=ex)

def main():
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1';n=activate()._lcbinint
 base=Path('tests/diagnostics/results/recal2026');rs=json.loads((base/'global-residual-fresh-holdout-20261013-v1/summary.json').read_text())['rows'];results=[]
 for r in rs:
  if r['s']!=1.1 or r['index']!=1 or r['nbin']!=16:continue
  im=min(n._binary_images(r['s'],1/r['q'],r['x'],r['y']),key=lambda p:p.magnification)
  values=[image_area(r,im.x,im.y,order) for order in (8,16,32)]
  t=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=16);flux=math.pi*r['rho']**2
  d=dict(input=r,image_x=im.x,image_y=im.y,areas=[v[0] for v in values],geometry=values[-1][1],image_magnifications=[v[0]/flux for v in values],corrected_error=abs(t['magnification']+(t['row_residual_candidate']['signed_area_residual']+values[-1][0])/flux-r['references'][-1]));results.append(d);print(d)
 out=base/'missed-image-cause-20261013-v1';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
