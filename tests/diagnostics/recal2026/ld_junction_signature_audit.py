"""Inspect retained rows at multiplicity changes; diagnostic fitting only."""
import json,math
from pathlib import Path
import numpy as np

def analyze(trace):
 runs=trace['boundary_diagnostics'];parent=list(range(len(runs)));by={}
 def root(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,r in enumerate(runs):by.setdefault(r['iy'],[]).append(i)
 for y,ids in by.items():
  for i in ids:
   for j in by.get(y+1,[]):
    if runs[i]['lo']<=runs[j]['hi']+1 and runs[j]['lo']<=runs[i]['hi']+1:parent[root(i)]=root(j)
 groups={}
 for i,r in enumerate(runs):groups.setdefault(root(i),[]).append(r)
 result=[]
 for rs in groups.values():
  rows={}
  for r in rs:
   a=rows.setdefault(r['iy'],[0.,0]);a[0]+=r['midpoint_area'];a[1]+=1
  ys=sorted(rows)
  for y in ys:
   if y+1 not in rows or rows[y][1]==rows[y+1][1]:continue
   xx=np.arange(-3,5,dtype=float);keys=[y+int(v) for v in xx]
   if any(k not in rows for k in keys):continue
   vals=np.array([rows[k][0] for k in keys]);train=np.array([0,1,3,4,6,7]);held=np.array([2,5])
   fits={}
   for basis in ['polynomial','tlog','sqrt_plus','linear_kink']:
    best=None
    for phase in ([.5] if basis=='polynomial' else np.linspace(.015625,.984375,32)):
     t=xx-phase
     singular=np.zeros_like(t) if basis=='polynomial' else t*np.log(np.abs(t)) if basis=='tlog' else np.sqrt(np.maximum(t,0)) if basis=='sqrt_plus' else np.abs(t)
     matrix=np.column_stack([np.ones(8),t,t*t]) if basis=='polynomial' else np.column_stack([np.ones(8),t,t*t,singular])
     coef=np.linalg.lstsq(matrix[train],vals[train],rcond=None)[0];fit=matrix@coef
     score=float(np.max(np.abs(fit[train]-vals[train])))
     candidate=dict(phase=float(phase),training_defect=score,held_defect=float(np.max(np.abs(fit[held]-vals[held]))),coefficients=coef.tolist())
     if best is None or score<best['training_defect']:best=candidate
    fits[basis]=best
   result.append(dict(y=y,counts=[rows[k][1] for k in keys],row_flux=vals.tolist(),fits=fits))
 return result

def main():
 out=Path('tests/diagnostics/results/recal2026/ld-junction-prototype-v1');t=json.load(open(out/'trace.json'));rows=analyze(t);(out/'signature.json').write_text(json.dumps(dict(rows=rows,scope='Offline diagnostic scan of phase with held-out rows. Not a runtime estimator or empirical calibration.'),indent=2)+'\n')
 for r in rows:print(r['y'],r['counts'],{k:(round(v['phase'],3),v['training_defect'],v['held_defect']) for k,v in r['fits'].items()})
if __name__=='__main__':main()
