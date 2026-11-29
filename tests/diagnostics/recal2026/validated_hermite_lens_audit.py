"""Local binary boundary certificates versus independent scalar quadrature."""
import os,json,math,time,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from .probe_build import activate

def main():
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
 n=activate()._lcbinint;base=Path('tests/diagnostics/results/recal2026');src=json.loads((base/'adaptive-image-area-v6/summary.json').read_text());inputs=[src['rows'][i]['input'] for i in (0,2,4,6,8)];rows=[]
 for r in inputs:
  es=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=16)['boundary_diagnostics'];pairs=[]
  for a in es:
   bs=[b for b in es if b['iy']==a['iy']+1 and a['lo']<=b['hi']+1 and b['lo']<=a['hi']+1]
   if len(bs)==1 and max(abs(a['lo']-bs[0]['lo']),abs(a['hi']-bs[0]['hi']))<=1:pairs.append((a,bs[0]))
  m1=1/(1+r['q']);m2=r['q']*m1;s=r['s'];shift=s*m1+r['x']
  def g(x,y):
   z=complex(x,y);f=z-m1/(z.conjugate()-s)-m2/z.conjugate()-complex(shift,r['y']);return abs(f)**2-r['rho']**2
  for index in sorted(set(int((len(pairs)-1)*f) for f in (.2,.5,.8))):
   a,b=pairs[index];h=a['cell_spacing'];ya=a['iy']*h;yb=b['iy']*h
   for side in ('left','right'):
    def guess(e):return (e['lo']-e['left_fraction'] if side=='left' else e['hi']+e['right_fraction'])*h
    xa,xb=guess(a),guess(b)
    def root(y):
     x=xa+(xb-xa)*(y-ya)/(yb-ya)
     for pad in (h*.1,h*.25,h*.5):
      if g(x-pad,y)*g(x+pad,y)<0:return brentq(lambda v:g(v,y),x-pad,x+pad,xtol=5e-15)
     raise ValueError('root bracket')
    try:
     vals=[root(y) for y in np.linspace(ya,yb,5)];span=max(vals)-min(vals)
     # box proposal only: existence/uniqueness is checked by the interval kernel.
     pad=max(span,h*.005);xl=min(vals)-pad;xr=max(vals)+pad
     t=time.perf_counter();v=n._validated_hermite_boundary(s,1/r['q'],r['x'],r['y'],r['rho'],xl,xr,ya,yb);dt=time.perf_counter()-t
     initial=dict(v);pending=[] if v['resolved'] else [(ya,yb,0)];parts=[v] if v['resolved'] else [];attempts=1;certificate_seconds=dt;unresolved=0
     while pending:
      aa,bb,depth=pending.pop();vs=[root(y) for y in np.linspace(aa,bb,5)];sp=max(vs)-min(vs);pd=max(sp,h*.005/(2**depth))
      tt=time.perf_counter();part=n._validated_hermite_boundary(s,1/r['q'],r['x'],r['y'],r['rho'],min(vs)-pd,max(vs)+pd,aa,bb);certificate_seconds+=time.perf_counter()-tt;attempts+=1
      if part['resolved']:parts.append(part)
      elif depth<4:pending.extend([(aa,(aa+bb)/2,depth+1),((aa+bb)/2,bb,depth+1)])
      else:unresolved+=1
     if not unresolved:
      v=dict(resolved=True,area_lower=float(np.nextafter(sum(p['area_lower'] for p in parts),-np.inf)),area_upper=float(np.nextafter(sum(p['area_upper'] for p in parts),np.inf)),remainder_upper=sum(p['remainder_upper'] for p in parts))
     ref,err=quad(root,ya,yb,epsabs=1e-13,epsrel=1e-11)
     def value_slope(y):
      xx=root(y);z=complex(xx,y);f=z-m1/(z.conjugate()-s)-m2/z.conjugate()-complex(shift,r['y']);k=m1/(z-s)**2+m2/z**2
      gx=2*(f.real*(1+k.real)-f.imag*k.imag);gy=2*(-f.real*k.imag+f.imag*(1-k.real));return xx,-gy/gx
     va,sa=value_slope(ya);vb,sb=value_slope(yb);vm,sm=value_slope((ya+yb)/2);hh=yb-ya
     hermite=hh*(va+vb)/2+hh*hh*(sa-sb)/12
     model=(8/15)*hh*abs(vm-(va+vb)/2-hh*(sa-sb)/8)+(4/3)*hh*hh*abs(sm-1.5*(vb-va)/hh+.25*(sa+sb))
     inside=v['resolved'] and v['area_lower']-err<=ref<=v['area_upper']+err
     assert not v['resolved'] or inside,(r,index,side,v,ref,err)
     rows.append(dict(input=r,side=side,ya=ya,yb=yb,xl=xl,xr=xr,reference=ref,reference_indicator=err,hermite=hermite,actual_hermite_error=abs(hermite-ref),model_indicator=model,bound_over_model=v["remainder_upper"]/max(model,1e-300),seconds=dt,certificate_seconds=certificate_seconds,attempts=attempts,initial=initial,retained_certified_parts=len(parts),unresolved_parts=unresolved,reference_contained=inside,**v))
    except ValueError as e:rows.append(dict(input=r,side=side,resolved=False,failure=str(e)))
 out=base/'validated-hermite-lens-v4';out.mkdir(exist_ok=False);result=dict(rows=rows,cases=len(rows),resolved=sum(v['resolved'] for v in rows),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Proposed regular graph boxes; unresolved boxes retained; reference is nonvalidated SciPy quadrature; local certificates only');(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print('cases',len(rows),'resolved',result['resolved'],'median seconds',np.median([v['seconds'] for v in rows if 'seconds' in v]))
if __name__=='__main__':main()
