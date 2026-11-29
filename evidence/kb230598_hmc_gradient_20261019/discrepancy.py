from common import *
from microlux.limb_darkening import LinearLimbDarkening
locations=json.loads((HERE/'discrepancy_locations.json').read_text());selected=[]
for lib in ['microlux','autodiff_vbm','vbm','microjax']:
 row=next(x for x in locations if x['library']==lib and x['profile']=='paper_ld')
 if not any(x['time']==row['time'] and x['ld']==row['ld'] for x in selected):selected.append(row)
(HERE/'selected_discrepancies.json').write_text(json.dumps(selected,indent=2)+'\n');rows=[]
def save(row):
 rows.append(row);(HERE/'discrepancy_sweep.json').write_text(json.dumps(rows,indent=2)+'\n');print(row,flush=True);(HERE/'audit-progress.json').write_text(json.dumps({'updated_unix':time.time(),'last':row.get('kind'),'rows':len(rows)})+'\n')
for item in selected:
 t=item['time'];ld=item['ld'];arg=np.array([t]);tau=(t-p['t0'])/p['tE'];x=p['u0']*np.sin(p['alpha'])-tau*np.cos(p['alpha']);y=-p['u0']*np.cos(p['alpha'])-tau*np.sin(p['alpha'])
 for tol in [1e-3,1e-5,1e-7]:
  for lib in ['lcbinint','vbm','autodiff_vbm']:
   if lib=='lcbinint':
    c=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=tol,finite_source_reltol=tol),limb_darkening=b.LimbDarkening.linear(ld));r=c(arg,p,with_diagnostics=True);a=np.asarray(r.magnifications);extra={'value_converged':np.asarray(r.value_converged).tolist(),'support_certified':np.asarray(r.support_certified).tolist(),'status_names':np.asarray(r.status_names).tolist()}
   elif lib=='vbm':
    c=b.VBM();c.Tol=c.RelTol=tol;c.a1=ld;c.a2=0.;a=np.asarray(c.BinaryLightCurve(vector.tolist(),arg)[0]);extra={}
   else:
    a=np.asarray(jax.jit(make_mag(lib,ld,tol))(jnp.asarray(vector),jnp.asarray(arg)));extra={}
   save({'kind':'direct_ld','source_library':item['library'],'time':t,'ld':ld,'tol':tol,'library':lib,'value':float(a[0]),**extra})
 if item['library']=='microlux':
  trajectory=jnp.asarray([x+1j*y]);ld_instance=LinearLimbDarkening(ld)
  for tol in [1e-3,1e-6]:
   for n in [10,40,160,640]:
    f=jax.jit(lambda z:b.microlux_model.extended_light_curve(z,p['s'],p['q'],p['rho'],tol=tol,retol=tol,limb_darkening=ld_instance,n_annuli=n));a=f(trajectory);b.block_tree(a);save({'kind':'microlux_annuli','time':t,'ld':ld,'tol':tol,'annuli':n,'value':float(np.asarray(a)[0])})
  uniform=b.VBM();uniform.Tol=uniform.RelTol=1e-8;uniform.a1=uniform.a2=0.
  def u(r):return uniform.BinaryMag2(p['s'],p['q'],x,y,p['rho']*float(r))
  full=u(1.)
  for n in [10,40,160,640]:
   f=np.sqrt(np.arange(1,n+1)/n);mu=np.sqrt(1-f*f);cum=(ld*(mu*mu-2/3*mu**3)-mu*mu)/(1-ld/3)+1;brightness=np.diff(cum,prepend=0)*n;vals=np.array([u(z) for z in f]);a=np.dot(np.diff(vals*f*f,prepend=0),brightness);save({'kind':'independent_vbm_uniform_annuli','time':t,'ld':ld,'annuli':n,'value':float(a),'uniform_full':full})
  for n in [64,256,1024]:
   nodes,weights=np.polynomial.legendre.leggauss(n);mu=(nodes+1)/2;weights/=2;vals=np.array([u(z) for z in np.sqrt(1-mu*mu)]);a=((1-ld)*full+ld*np.dot(weights*(1-mu*mu),vals))/(1-ld/3);save({'kind':'independent_vbm_radial_identity','time':t,'ld':ld,'quadrature_order':n,'value':float(a)})
 if item['library']=='autodiff_vbm':
  for n in [1,2,4,8]:
   c=b.VBM();c.Tol=c.RelTol=1e-3;c.a1=ld;c.a2=0.;c.minannuli=n;a=c.BinaryLightCurve(vector.tolist(),arg)[0][0];save({'kind':'vbm_minannuli','time':t,'ld':ld,'minannuli':n,'tol':1e-3,'value':float(a)})
(HERE/'audit-completion.json').write_text(json.dumps({'complete':True,'rows':len(rows),'native_sha256':b.digest(b.lcbinint_native.__file__),'source_changed':False},indent=2)+'\n')
