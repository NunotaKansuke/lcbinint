from pathlib import Path
import os,sys,json,time,statistics,hashlib
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'build-route-unified'))
sys.meta_path[:]=[f for f in sys.meta_path if 'editable' not in getattr(f,'__module__','')]
import numpy as np
import lcbinint as lc
assert Path(lc.__file__).is_relative_to(ROOT/'build-route-unified')
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
p=dict(t0=0.,tE=10.,u0=-.01,alpha=180.,s=1.5,q=.01,rho=.001)
t=np.linspace(-.8,.8,401)
curve=lc.LightCurve(options=lc.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-4,finite_source_reltol=1e-4,finite_source_backend='algebraic_boundary'),limb_darkening=lc.LimbDarkening.linear(.5))
# Warm code/quadrature on a different lens, then every target call clears epoch caches.
curve([1.],dict(p,s=1.7),with_gradient=True)
records=[]
for repeat in range(7):
 for grad in ((False,True) if repeat%2==0 else (True,False)):
  start=time.perf_counter();v=curve(t,p,with_gradient=grad,with_diagnostics=True);elapsed=(time.perf_counter()-start)*1e3
  d=v.diagnostics;sec=np.asarray(d['seconds'])*1e3;methods=np.asarray(d['finite_source_method_name'])
  rec=dict(grad=grad,ms=elapsed,epochs_ms=float(sec.sum()),python_and_batch_ms=float(elapsed-sec.sum()),routes={})
  for m in np.unique(methods):
   mask=methods==m;rec['routes'][m]=dict(n=int(mask.sum()),ms=float(sec[mask].sum()),nodes=int(np.asarray(d['node_evaluations'])[mask].sum()))
  records.append(rec)
  if repeat==0:
   np.savez(Path(__file__).with_name('gradient.npz' if grad else 'value.npz'),times=t,magnifications=v.magnifications,seconds=sec,methods=methods,nodes=d['node_evaluations'],stops=d['stop'],**({'gradients':v.gradients,'gradient_stops':d['gradient_stop']} if grad else {}))
summary={}
for grad in (False,True):
 rows=[r for r in records if r['grad']==grad];summary[str(grad)]={k:statistics.median(r[k] for r in rows) for k in ['ms','epochs_ms','python_and_batch_ms']}
 summary[str(grad)]['routes']={m:{k:statistics.median(r['routes'][m][k] for r in rows) for k in ['n','ms','nodes']} for m in rows[0]['routes']}
output=dict(params=p,atol=1e-4,rtol=1e-4,limb=.5,python=lc.__file__,native=lc._native.__file__,native_sha256=hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest(),summary=summary,records=records)
Path(__file__).with_name('breakdown.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(summary,indent=2))
