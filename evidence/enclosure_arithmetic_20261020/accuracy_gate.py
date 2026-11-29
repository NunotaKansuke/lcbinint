from pathlib import Path
root=Path.cwd();e=root/'evidence/enclosure_arithmetic_20261020'
exec(compile((root/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'setup','exec'))
e=root/'evidence/enclosure_arithmetic_20261020'
import VBMicrolensing
from scipy.integrate import quad
import hashlib
print('NATIVE',hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest(),flush=True)
vb=VBMicrolensing.VBMicrolensing();vb.Tol=vb.RelTol=1e-10;vb.a1=0.;vb.a2=0.
old=np.load(e/'baseline-phase2-values.npz');rows=[]
for profile in ['uniform','paper_ld']:
 groups={}
 for d in info['datasets']:
  ld=0. if profile=='uniform' else coeff[d['band']];groups.setdefault(ld,[]).append(epochs[d['name']])
 for i,ld in enumerate(sorted(groups)):
  t=np.concatenate(groups[ld]);c=model(ld);value=np.asarray(c(t,p).magnifications);before=old[f'kepler__{profile}__{i}__mu'];changed=np.flatnonzero(abs(value-before)/np.maximum(1.,abs(before))>0)
  prior_rows=json.loads((root/'evidence/orbital_cost_reduction_20261020/accuracy2-gate.json').read_text())['rows'];prior_indices=next(z['indices'] for z in prior_rows if z['profile']==profile and z['limb']==ld);sampled=np.unique(np.concatenate([prior_indices,np.linspace(0,len(t)-1,12,dtype=int),np.random.default_rng(783).choice(len(t),32,replace=False),np.argsort(abs(value-before)/np.maximum(1.,abs(before)))[-32:]])).astype(int);ts=t[sampled];tight=np.asarray(model(ld,tol=1e-9)(ts,p).magnifications);geo=c.finite_source_geometry(ts,p);qs=np.broadcast_to(np.asarray(geo.mass_ratio),len(ts))
  reference=[];refinement=[]
  for s,q,x,y in zip(geo.separation,qs,geo.source_x,geo.source_y):
   disk=lambda radius:vb.BinaryMag(float(s),float(q),float(x),float(y),float(radius),1e-10)
   full=disk(p['rho'])
   if ld==0.:reference.append(full);refinement.append(0.);continue
   def integrand(mu):
    return (1-mu*mu)*disk(p['rho']*np.sqrt(max(0.,1-mu*mu)))
   estimates=[]
   for tol in [2e-10,5e-11]:
    val,error=quad(integrand,0.,1.,epsabs=tol*max(1.,full),epsrel=tol,limit=500)
    estimates.append(((1-ld)*full+ld*val)/(1-ld/3))
   delta=abs(estimates[-1]-estimates[-2])/max(1.,abs(estimates[-1]))
   assert delta<1e-8,(s,q,x,y,ld,delta)
   assert ld*error/(1-ld/3)/max(1.,abs(estimates[-1]))<1e-8,(s,q,x,y,ld,error)
   reference.append(estimates[-1]);refinement.append(delta)
  ref=np.array(reference);scale=np.maximum(1.,abs(ref));err=abs(value[sampled]-ref)/scale;prior=abs(before[sampled]-ref)/scale;tight_error=abs(tight-ref)/scale
  row={'profile':profile,'limb':ld,'n':len(sampled),'changed_at_any_precision':len(changed),'max_new_error':float(err.max()),'max_previous_error':float(prior.max()),'max_tight_lc_error':float(tight_error.max()),'max_annulus_refinement':float(max(refinement)),'indices':sampled.tolist(),'times':ts.tolist(),'new':value[sampled].tolist(),'previous':before[sampled].tolist(),'tight_lc':tight.tolist(),'independent_reference':ref.tolist()};rows.append(row);print({k:v for k,v in row.items() if isinstance(v,(str,int,float))},flush=True)
  (e/'accuracy-gate-progress.json').write_text(json.dumps(rows,indent=2))
  assert np.isfinite(ref).all();assert np.max(err)<=1e-3;assert np.max(tight_error)<5e-7
(e/'accuracy-gate.json').write_text(json.dumps({'passed':True,'reference':'VBM uniform disks; adaptive LD annulus integration with repeated tolerance','rows':rows},indent=2))
