exec(compile(open(__file__.replace('radial_identity.py','sweep.py')).read().split('rows=[]')[0],__file__,'exec'))
# Integration by parts of I(r)=1-c+c*sqrt(1-r^2/R^2):
# A_LD=[(1-c) A_U(R)+c integral_0^1 (1-mu^2) A_U(R sqrt(1-mu^2)) dmu]/(1-c/3).
rows=[]
for case,index in [('broad_source_uniform',132),('broad_source_uniform',200),('large_source_uniform',200),('large_source_uniform',378),('near_limb_contact_117',14),('near_limb_contact_117',17),('near_limb_contact_117',20)]:
 params=json.loads((base/case/'lcbinint/result.json').read_text())['params'];t=float(np.load(base/case/'lcbinint/raw.npz')['times'][index]);v=b.parameter_vector(params);tau=(t-params['t0'])*np.exp(-v[5]);x=params['u0']*np.sin(params['alpha'])-tau*np.cos(params['alpha']);y=-params['u0']*np.cos(params['alpha'])-tau*np.sin(params['alpha'])
 c=b.VBM();c.Tol=c.RelTol=1e-8;c.a1=0.;c.a2=0.
 curve=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-8,finite_source_reltol=1e-8),limb_darkening=b.LimbDarkening.linear(0.))
 for lib in ['vbm','lcbinint']:
  def uniform(frac):
   if lib=='vbm':return c.BinaryMag2(params['s'],params['q'],x,y,params['rho']*frac)
   return float(np.asarray(curve([t],dict(params,rho=params['rho']*frac)).magnifications)[0])
  full=uniform(1.)
  for n in [32,128,512]:
   nodes,weights=np.polynomial.legendre.leggauss(n);mu=(nodes+1)/2;weights=weights/2;vals=np.array([uniform(float(z)) for z in np.sqrt(1-mu*mu)]);ld=(.5*full+.5*np.dot(weights*(1-mu*mu),vals))/(1-.5/3)
   row={'case':case,'index':index,'time':t,'uniform_engine':lib,'quadrature_order':n,'reconstructed_ld':float(ld),'uniform_full':float(full),'uniform_min':float(vals.min()),'uniform_max':float(vals.max())};rows.append(row);(OUT/'radial_identity.json').write_text(json.dumps(rows,indent=2)+'\n');print(row,flush=True)
  for n in [10,40,160]:
   f=np.sqrt(np.arange(1,n+1)/n);mu=np.sqrt(1-f*f);cum=(.5*(mu*mu-2/3*mu**3)-mu*mu)/(1-.5/3)+1;brightness=np.diff(cum,prepend=0)*n;vals=np.array([uniform(float(z)) for z in f]);ld=float(np.dot(np.diff(vals*f*f,prepend=0),brightness));row={'case':case,'index':index,'time':t,'uniform_engine':lib,'annuli':n,'reconstructed_ld':ld};rows.append(row);(OUT/'radial_identity.json').write_text(json.dumps(rows,indent=2)+'\n');print(row,flush=True)
