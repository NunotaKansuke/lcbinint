"""Cheap transformed-tip indicator checked against analytic ellipse segments."""
import math,json,hashlib
from pathlib import Path
import mpmath as mp
from .probe_build import activate

def main():
 n=activate()._lcbinint;mp.mp.dps=80;rows=[]
 for a,b in ((.1,.01),(.001,.3),(1.,1.)):
  for fraction in (.05,.5,.95):
   end=math.sqrt(b*fraction)
   def node(u):
    v=2/b-u*u/(b*b);root=math.sqrt(v)
    return [4*a*u*u*root,8*a*u*root-4*a*u**3/(b*b*root)]
   aa=mp.mpf(a);bb=mp.mpf(b);yy=-bb+mp.mpf(end)**2
   def primitive(y):return aa*(y*mp.sqrt(1-(y/bb)**2)+bb*mp.asin(y/bb))
   ref=primitive(yy)-primitive(-bb)
   for relative_budget in (1e-5,1e-7):
    tolerance=float(abs(ref))*relative_budget;v=n._adaptive_function_integral(node,0.,end,tolerance,40000);error=float(abs(mp.mpf(v['area'])-ref))
    assert v['target_met'] and error<=tolerance,(a,b,fraction,v,error,tolerance)
    assert v['new_nodes']==1+2*v['splits']
    rows.append(dict(a=a,b=b,fraction=fraction,reference=str(ref),tolerance=tolerance,error=error,**v))
 out=Path('tests/diagnostics/results/recal2026/adaptive-tip-model-v1');out.mkdir(exist_ok=False);result=dict(rows=rows,cases=len(rows),max_error_over_budget=max(v['error']/v['tolerance'] for v in rows),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Independent analytic transformed ellipse caps; approximate estimator, not guarantee for all lens tips');(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print('ellipse tips',len(rows),'max error/budget',result['max_error_over_budget'])
if __name__=='__main__':main()
