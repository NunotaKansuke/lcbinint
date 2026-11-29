from pathlib import Path
import sys,os,json,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'evidence/kb230598_hmc_gradient_20261019'))
from common import *
HERE=Path(__file__).resolve().parent;rows=[];v=jnp.asarray(vector)
for profile in ['uniform','paper_ld']:
 layout,groups=joint_data(profile)
 for item,args in zip(layout,groups):
  ld=item['ld'];t=args[0];numpy_t=np.asarray(t);fn=jax.jit(make_mag('lcbinint',ld));native=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-3,finite_source_reltol=1e-3),limb_darkening=b.LimbDarkening.linear(ld));samples={};values={}
  for kind,call in [('jax_public',lambda:fn(v,t)),('numpy_public',lambda:native(numpy_t,p).magnifications)]:
   first=call();b.block_tree(first);ss=[]
   for _ in range(5):
    start=time.perf_counter();out=call();b.block_tree(out);ss.append(time.perf_counter()-start)
   samples[kind]={'samples_seconds':ss,'median_seconds':float(np.median(ss))};values[kind]=np.asarray(out)
  rows.append({'profile':profile,'ld':ld,'n':len(t),'timing':samples,'jax_native_max_relative_difference':float(np.max(abs(values['jax_public']-values['numpy_public'])/abs(values['numpy_public'])))})
(HERE/'lc_reference.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows),flush=True)
