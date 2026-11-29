exec(compile(open(__file__.replace('microjax_contact.py','sweep.py')).read().split('rows=[]')[0],__file__,'exec'))
from microjax.inverse_ray.cpu.cartesian_limb_dark import mag_limb_dark_cartesian_adaptive
case='near_limb_contact_117';params=json.loads((base/case/'lcbinint/result.json').read_text())['params'];t=float(np.load(base/case/'lcbinint/raw.npz')['times'][20]);v=b.parameter_vector(params);v[3]+=np.pi;tau=(t-v[6])*np.exp(-v[5]);w=-v[2]*np.sin(v[3])+tau*np.cos(v[3])+1j*(v[2]*np.cos(v[3])+tau*np.sin(v[3]))
fn=b.jax.jit(lambda w:mag_limb_dark_cartesian_adaptive(w,params['rho'],s=params['s'],q=params['q'],u1=.5,rtol=1e-6,n_limb=96,return_info=True))
r=fn(b.jnp.asarray(w));b.block_tree(r);row={k:np.asarray(v).tolist() for k,v in r._asdict().items()};(OUT/'microjax_contact.json').write_text(json.dumps({'case':case,'time':t,'w':[w.real,w.imag],'diagnostic_api':'mag_limb_dark_cartesian_adaptive','rtol':1e-6,'n_limb':96,'result':row},indent=2)+'\n');print(row,flush=True)
