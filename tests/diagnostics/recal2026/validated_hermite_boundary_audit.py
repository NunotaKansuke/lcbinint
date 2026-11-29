"""Independent analytic single-lens graph integrals and local bound cost."""
import json,math,time
import mpmath as mp
from pathlib import Path
from .probe_build import activate

def main():
 n=activate()._lcbinint;rows=[];rho=.2;mp.mp.dps=80
 for outer in (True,False):
  radius=(math.sqrt(rho*rho+4)+(rho if outer else -rho))/2
  for h in (.02,.01,.005,.0025):
   ya=.1;yb=ya+h
   x0=math.sqrt(radius*radius-yb*yb);x1=math.sqrt(radius*radius-ya*ya)
   pad=(x1-x0)
   t=time.perf_counter();v=n._validated_hermite_boundary(0.,1.,0.,0.,rho,x0-pad,x1+pad,ya,yb);dt=time.perf_counter()-t
   rr=(mp.sqrt(mp.mpf(rho)**2+4)+(mp.mpf(rho) if outer else -mp.mpf(rho)))/2
   def primitive(y):
    y=mp.mpf(y);return (y*mp.sqrt(rr*rr-y*y)+rr*rr*mp.asin(y/rr))/2
   exact=primitive(yb)-primitive(ya)
   if v['resolved']:assert v['area_lower']<=exact<=v['area_upper'],(v,exact)
   rows.append(dict(outer=outer,h=h,exact=str(exact),seconds=dt,**v))
 out=Path('tests/diagnostics/results/recal2026/validated-hermite-boundary-v3');out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,resolved=sum(r['resolved'] for r in rows),scope='Analytic centred single lens, one smooth boundary graph; global support and tips not certified'),indent=2)+'\n');print(rows)
if __name__=='__main__':main()
