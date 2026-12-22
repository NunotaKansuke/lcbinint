import sys,csv,json
from pathlib import Path
import numpy as np
w=Path(__file__).resolve().parent;root=w.parents[2];build=root/'build-accuracy-20261127/angular-main/ffi-build'
sys.meta_path[:]=[h for h in sys.meta_path if 'editable' not in str(h)]
sys.path.insert(0,str(build))
import lcbinint as lc
assert Path(lc._native.__file__).is_relative_to(build)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
inputs={r['geom_id']:r for r in rows(w.parent/'adaptive-vbm-six-panel-20261014/inputs.tsv')}
names=['s','q','u0','alpha','rho','tE','t0']
profile=sys.argv[1];c=.5 if profile=='linear' else 0.
def model(tol):
 return lc.LightCurve(lens='binary',ld_c=c,options=lc.Options(coordinates='vbm',binary_integration_chart='angular',finite_source_tol=tol,finite_source_reltol=tol))
strict=model(1e-7); records=rows(w/(profile+'-1.tsv'))
first=[json.loads(l) for l in (w/(profile+'-check.jsonl')).open()]
pending={(r['id'],r['tol']) for r in first if r['flag']=='0' and not(r['ok'] and r['drift']<=r['tol']/4)}
with (w/(profile+'-second.jsonl')).open('w',buffering=1) as f:
 for tol in (1e-3,1e-4):
  m=model(tol);pool=[r for r in records if float(r['target'])==tol]
  controls=[r for r in pool if r['valid']=='1'][::34]
  for r in [r for r in pool if r['valid']=='0']+controls:
   if (r['geom_id'],tol) not in pending:continue
   id=r['geom_id'];row=inputs[id];s,q,y,rho,t=map(float,[row[k] for k in ('s','q','y','rho','time')])
   p=dict(s=s,q=q,u0=-y,alpha=0.,rho=rho,tE=1.,t0=0.);epoch=np.array([t])
   ans=m(epoch,p,with_gradient=True,with_diagnostics=True);g=ans.gradients[0,[ans.gradient_parameters.index(k) for k in names]]
   # Bound trajectory displacement relative to the source radius, and fractional changes of positive parameters.
   h=1e-3*np.array([min(s,rho),min(q,rho),rho,min(1.,rho/max(np.hypot(t,y),1e-12)),rho,min(1.,rho/max(abs(t),1e-12)),rho])
   ds=[];ok=True
   for step in (h,.5*h,.25*h):
    d=[]
    for n,hn in zip(names,step):
     hi=strict(epoch,dict(p,**{n:p[n]+hn}));lo=strict(epoch,dict(p,**{n:p[n]-hn}))
     ok=ok and bool(hi.value_converged[0] and lo.value_converged[0])
     d.append((hi.magnifications[0]-lo.magnifications[0])/(2*hn))
    ds.append(np.array(d))
   scale=np.maximum(1.,abs(ds[-1]))
   drift=float(np.max(np.maximum(abs(ds[1]-ds[0]),abs(ds[2]-ds[1]))/scale))
   e=abs(g-ds[-1])/scale;j=int(np.argmax(e))
   print(json.dumps(dict(id=id,tol=tol,flag=r['valid'],replay=bool(ans.gradient_valid[0]),reason=ans.gradient_stop[0],ok=ok,drift=drift,error=float(e[j]),worst=names[j],computed=float(g[j]),fd=float(ds[-1][j]))),file=f)
