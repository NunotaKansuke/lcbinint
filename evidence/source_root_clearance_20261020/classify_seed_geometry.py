from pathlib import Path
import os,csv,json
os.sched_setaffinity(0,{0})
import numpy as np
from scipy.optimize import minimize_scalar
p=Path('evidence/source_root_clearance_20261020');rows=list(csv.DictReader((p/'seed-geometry-baseline.csv').open()));out=[];rho=.0012494568390355699
for i,row in enumerate(rows):
 s=float(row['s']);raw=float(row['q']);q=min(raw,1/raw);m1=1/(1+q);m2=q*m1;a=-s if raw<1 else s;source=complex(float(row['x']),float(row['y']))
 def evaluate(phi,details=False):
  phase=np.exp(1j*phi);roots=np.roots(np.array([m2*a*a,-2*m2*a,1-phase*a*a,2*phase*a,-phase],complex)[::-1]);caustic=roots-m1/(roots.conjugate()-a)-m2/roots.conjugate()-a*m1;dist=abs(caustic-source);j=int(dist.argmin());z=roots[j];residual=abs(abs(m1/(z-a)**2+m2/z**2)-1)
  return (float(dist[j]),float(residual)) if details else float(dist[j])
 grid=np.linspace(0,2*np.pi,1024,endpoint=False);distance=np.array([evaluate(phi) for phi in grid]);k=int(distance.argmin());step=2*np.pi/1024;opt=minimize_scalar(evaluate,bounds=(grid[k]-step,grid[k]+step),method='bounded',options={'xatol':1e-12});best=min([(evaluate(grid[k],True),grid[k]),(evaluate(opt.x,True),float(opt.x))],key=lambda x:x[0][0]);(d,res),phi=best
 assert res<1e-7,(i,res)
 out.append({'index':int(row['index']),'s':s,'q':raw,'distance_over_rho':d/rho,'critical_residual':res,'phase':phi,'witness_inside':d<rho*(1-1e-7),'sampled_vertex_over_rho':float(row['vertex_rho'])})
 if i%20==0:print(i,len(rows),flush=True)
 (p/'seed-geometry-independent-progress.json').write_text(json.dumps(out,indent=2))
result={'n':len(out),'q_normalized':q,'inside_witnesses':sum(r['witness_inside'] for r in out),'others':sum(not r['witness_inside'] for r in out),'outside_is_not_proven':True,'method':'Independent NumPy critical quartics, 1024 phase grid and local bounded phase minimization; inside witnesses only, not a global distance proof','rows':out};(p/'seed-geometry-independent.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'},flush=True)
