"""Explore no-new-map internal tips/gaps using existing row geometry."""
import json,math
from pathlib import Path
import numpy as np
from .lens_endpoint_model_audit import chains,fast_model
from mpmath import zeta as hurwitz

def main():
 b=Path('tests/diagnostics/results/recal2026');saved=json.loads((b/'shared-flux-gap-diagnostic-v1/summary.json').read_text())['rows']
 for item in saved:
  es=item['events'];h=es[0]['cell_spacing'];by={}
  for e in es:by.setdefault(e['iy'],[]).append(e)
  gaps=[]
  for iy,ee in by.items():
   ee=sorted(ee,key=lambda e:e['lo'])
   for l,u in zip(ee,ee[1:]):
    width=u['lo']-u['left_fraction']-l['hi']-l['right_fraction'];gaps.append(dict(iy=iy,lo=l['hi'],hi=u['lo'],midpoint_area=width*h*h,cell_spacing=h,outer_weight=1))
  total=0
  for sign,nodes in [(1,es),(-1,gaps)]:
   for direction,seq in chains(nodes):
    first=seq[0]
    if sign==1 and first['iy'] in [min(by),max(by)]:continue
    if sign==-1 and not any(p['lo']<=first['lo'] and p['hi']>=first['hi'] for p in by.get(first['iy']-direction,[])):continue
    w=np.array([e['midpoint_area']/h/h for e in seq]);model=fast_model(w,1,[1,1]);
    if not model:print('failed',sign,first['iy']);continue
    eta=model['eta'];v=w*w;c2=.5*(v[2]-2*v[1]+v[0]);c1=v[1]-v[0]-c2;a=math.sqrt(c1-2*eta*c2);bb=c2/(2*a)
    defect=sign*(-a*hurwitz(-.5,eta)-bb*hurwitz(-1.5,eta))*h*h/(math.pi*item['input']['rho']**2);total+=defect
    print(item['input']['s'],sign,first['iy'],model['fourth_defect'],defect)
  print('total',total)
if __name__=='__main__':main()
