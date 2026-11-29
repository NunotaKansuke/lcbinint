"""Independent toy saddle: LD row integral has t log|t|, not sqrt(t)."""
import json,math
from pathlib import Path
from scipy.integrate import quad

def main():
 rows=[]
 for t in [-.01,-.001,-.0001,-.00001,.00001,.0001,.001,.01]:
  lower=math.sqrt(t) if t>0 else 0.
  numeric=2*quad(lambda x:math.sqrt(max(0,x*x-t)),lower,1,epsabs=1e-13,epsrel=1e-13,limit=150)[0]
  root=math.sqrt(1-t)
  exact=root-t*math.log((1+root)/math.sqrt(abs(t)))
  regular=1-(.5+math.log(2))*t
  predicted=regular+.5*t*math.log(abs(t))
  rows.append(dict(t=t,numeric=numeric,exact=exact,analytic_difference=abs(numeric-exact),asymptotic_difference=abs(exact-predicted),next_order_coefficient=(exact-predicted)/(t*t)))
 out=Path('tests/diagnostics/results/recal2026/ld-saddle-row-model-v1');out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,scope='Analytic toy saddle depth=x*x-t and independent SciPy integral. Establishes possible missing LD singular basis, not a fit to actual lens geometry.'),indent=2)+'\n')
 print('max integration difference',max(r['analytic_difference'] for r in rows),'next-order coefficients',[r['next_order_coefficient'] for r in rows])
if __name__=='__main__':main()
