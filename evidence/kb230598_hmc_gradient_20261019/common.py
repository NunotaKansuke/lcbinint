from pathlib import Path
import os,sys,json,types,time
os.environ['PYTHONDONTWRITEBYTECODE']='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];BASE=ROOT/'evidence/kb230598_static_native_api_comparison_20261019'
os.environ['XDG_CACHE_HOME']=str(HERE/'cache');os.environ['MPLCONFIGDIR']=str(HERE/'mpl')
src=ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py';code=src.read_text().replace('build-route-unified/lcbinint','build-point-selector/lcbinint');b=types.ModuleType('bench');b.__file__=str(src);exec(compile(code,str(src),'exec'),b.__dict__)
np,jax,jnp=b.np,b.jax,b.jnp
info=json.loads((BASE/'inputs.json').read_text());p=info['params'];vector=b.parameter_vector(p);coeff={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025}
assert b.digest(b.lcbinint_native.__file__)==info['lcbinint_native_sha256']
def make_mag(lib,ld,tol=1e-3):
 if lib=='lcbinint':
  c=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=tol,finite_source_reltol=tol),limb_darkening=b.LimbDarkening.linear(ld))
  def f(v,t):
   params=dict(s=jnp.exp(v[0]),q=jnp.exp(v[1]),u0=v[2],alpha=v[3],rho=jnp.exp(v[4]),tE=jnp.exp(v[5]),t0=v[6])
   return c(t,params).magnifications
  return f
 if lib=='autodiff_vbm':
  c=b.AutodiffVBM();c.Tol=c.RelTol=tol
  return lambda v,t:c.BinaryLightCurve(v,t,a1=ld or None)[0]
 if lib=='microlux':
  return lambda v,t:b.microlux_model.binary_mag(v[6],v[2],jnp.exp(v[5]),jnp.exp(v[4]),jnp.exp(v[1]),jnp.exp(v[0]),(v[3]+jnp.pi)*180/jnp.pi,t,tol=tol,retol=tol,limb_darkening_coeff=ld or None)
 if lib=='microjax':
  def f(v,t):
   a=v[3]+jnp.pi;tau=(t-v[6])*jnp.exp(-v[5]);w=-v[2]*jnp.sin(a)+tau*jnp.cos(a)+1j*(v[2]*jnp.cos(a)+tau*jnp.sin(a))
   return b.microjax_mag_binary(w,jnp.exp(v[4]),s=jnp.exp(v[0]),q=jnp.exp(v[1]),u1=ld,backend='cpu')
  return f
 raise ValueError(lib)
def profile_nll(A,flux,error):
 w=1/(error*error);total=jnp.sum(w);abar=jnp.sum(w*A)/total;ybar=jnp.sum(w*flux)/total;ac=A-abar;yc=flux-ybar
 fs=jnp.sum(w*ac*yc)/jnp.sum(w*ac*ac);fb=ybar-fs*abar
 residual=(flux-(fs*A+fb))/error
 return .5*jnp.sum(residual*residual)
def make_objective(lib,ld,tol=1e-3):
 mag=make_mag(lib,ld,tol)
 return lambda v,t,y,e:profile_nll(mag(v,t),y,e)

def joint_data(profile,subset=False,stress=False):
 photo=np.load(HERE/'photometry.npz');epochs=np.load(info['epochs_path']);groups={}
 for index,d in enumerate(info['datasets']):
  ld=0. if profile=='uniform' else coeff[d['band']];t=epochs[d['name']];y=photo[d['name']+'__flux'];e=photo[d['name']+'__error']
  if subset:
   near=np.flatnonzero(abs(t-p['t0'])<5);ix=np.unique(np.r_[np.linspace(0,len(t)-1,4,dtype=int),near[np.linspace(0,len(near)-1,4,dtype=int)]])
   if stress:
    special=[10063.790305,10063.864003,10064.89113];ix=np.unique(np.r_[ix,[int(np.argmin(abs(t-a))) for a in special]])
   t,y,e=t[ix],y[ix],e[ix]
  groups.setdefault(ld,[]).append((t,y,e,np.full(len(t),index,dtype=np.int32)))
 args=[];layout=[]
 for ld,items in sorted(groups.items()):
  data=[np.concatenate([row[i] for row in items]) for i in range(4)];layout.append({'ld':ld,'n':len(data[0])});args.append(tuple(jnp.asarray(a) for a in data))
 return layout,tuple(args)

def joint_profile_nll(A,y,e,ids):
 w=1/(e*e);segment=lambda a:jax.ops.segment_sum(a,ids,num_segments=18)
 total=segment(w);total=jnp.where(total>0,total,1.);abar=segment(w*A)/total;ybar=segment(w*y)/total;ac=A-abar[ids];yc=y-ybar[ids]
 variance=segment(w*ac*ac);variance=jnp.where(variance>0,variance,1.);fs=segment(w*ac*yc)/variance;fb=ybar-fs*abar
 residual=(y-(fs[ids]*A+fb[ids]))/e
 return .5*jnp.sum(residual*residual)

def make_joint(lib,layout,tol=1e-3):
 functions=[make_mag(lib,g['ld'],tol) for g in layout]
 def objective(v,groups):
  mags=[fn(v,args[0]) for fn,args in zip(functions,groups)]
  A=jnp.concatenate(mags);y=jnp.concatenate([a[1] for a in groups]);e=jnp.concatenate([a[2] for a in groups]);ids=jnp.concatenate([a[3] for a in groups])
  return joint_profile_nll(A,y,e,ids)
 return objective
