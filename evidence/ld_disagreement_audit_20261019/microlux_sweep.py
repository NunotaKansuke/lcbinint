exec(compile(open(__file__.replace('microlux_sweep.py','sweep.py')).read().split('rows=[]')[0],__file__,'exec'))
rows=[]
for case,indices in selection.items():
 params=json.loads((base/case/'lcbinint/result.json').read_text())['params'];ts=np.load(base/case/'lcbinint/raw.npz')['times'][indices];v=b.parameter_vector(params);v[3]+=np.pi
 for ld in [0.,.5]:
  for tol in [1e-3,1e-5,1e-7]:
   start=time.monotonic()
   r=b.microlux_model.binary_mag(v[6],v[2],np.exp(v[5]),np.exp(v[4]),np.exp(v[1]),np.exp(v[0]),v[3]*180/np.pi,b.jnp.asarray(ts),tol=tol,retol=tol,limb_darkening_coeff=ld or None)
   b.block_tree(r);row={'case':case,'indices':indices,'ld':ld,'tol':tol,'values':np.asarray(r).tolist(),'seconds':time.monotonic()-start};rows.append(row);(OUT/'microlux_sweep.json').write_text(json.dumps(rows,indent=2)+'\n');print(row,flush=True)
