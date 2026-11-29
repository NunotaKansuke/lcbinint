from common import *
rows=[];v=np.asarray(vector);scale=np.array([1.,1.,.01,1.,1.,1.,.1]);h=1e-4*scale
for profile in ['uniform','paper_ld']:
 layout,groups=joint_data(profile);groups=[tuple(np.asarray(x) for x in a) for a in groups];models=[]
 for group in layout:
  c=b.VBM();c.Tol=c.RelTol=1e-3;c.a1=group['ld'];c.a2=0.;models.append(c)
 def objective(v):
  A=np.concatenate([np.asarray(c.BinaryLightCurve(v.tolist(),a[0])[0]) for c,a in zip(models,groups)]);y=np.concatenate([a[1] for a in groups]);e=np.concatenate([a[2] for a in groups]);ids=np.concatenate([a[3] for a in groups]);w=1/e**2
  segment=lambda x:np.bincount(ids,weights=x,minlength=18)
  total=segment(w);abar=segment(w*A)/total;ybar=segment(w*y)/total;ac=A-abar[ids];yc=y-ybar[ids];fs=segment(w*ac*yc)/segment(w*ac*ac);fb=ybar-fs*abar
  return .5*np.sum(((y-fs[ids]*A-fb[ids])/e)**2)
 def vg(v):
  value=objective(v);grad=np.array([(objective(v+np.eye(7)[i]*h[i])-objective(v-np.eye(7)[i]*h[i]))/(2*h[i]) for i in range(7)]);return value,grad
 start=time.monotonic();loss,grad=vg(v);first=time.monotonic()-start;samples={'value':[],'value_and_gradient':[]}
 for i in range(7):
  for kind,f in [('value',objective),('value_and_gradient',vg)]:
   start=time.perf_counter();f(v);samples[kind].append(time.perf_counter()-start)
 row={'library':'vbm','profile':profile,'layout':layout,'n':sum(x['n'] for x in layout),'method':'central_finite_difference_15_value_calls','steps':h.tolist(),'loss':loss,'gradient':grad.tolist(),'first_seconds':first,'seconds':samples,'median_seconds':{k:float(np.median(x)) for k,x in samples.items()},'success':bool(np.isfinite(grad).all())};rows.append(row);(HERE/'vbm_timings.json').write_text(json.dumps(rows,indent=2)+'\n');print(row,flush=True)
