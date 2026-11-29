from pathlib import Path
import os,sys,json,hashlib,time
os.environ['OPENBLAS_NUM_THREADS']='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'evidence/library_comparison_20261016/vbm561'))
from VBMicrolensing import VBMicrolensing
import VBMicrolensing as module
base=ROOT/'evidence/paired_ld_api_comparison_20261018_v2'
p=json.loads((base/'shards/near_limb_contact_117/vbm/result.json').read_text())['params']
v=[np.log(p['s']),np.log(p['q']),p['u0'],p['alpha'],np.log(p['rho']),np.log(p['tE']),p['t0']]
t=np.load(base/'shards/near_limb_contact_117/vbm/raw.npz')['times']
rows=[]
for ld,profile in [(0.,'uniform'),(.5,'linear_ld05')]:
 for tol in [1e-3,1e-5,1e-7,1e-9]:
  b=VBMicrolensing();b.Tol=b.RelTol=tol;b.a1=ld;b.a2=0.
  start=time.monotonic();a=np.asarray(b.BinaryLightCurve(v,t)[0]);elapsed=time.monotonic()-start
  row={'ld':ld,'tol':tol,'values':a.tolist(),'seconds':elapsed}
  for lib in ['lcbinint','microlux','microjax','autodiff_vbm']:
   x=np.load(base/'shards/near_limb_contact_117'/lib/'raw.npz')['value__'+profile+'__value']
   row[lib+'_max_rel']=float(np.max(abs(a-x)/abs(x)))
  rows.append(row);print(ld,tol,a[8],elapsed,{k:v for k,v in row.items() if k.endswith('max_rel')},flush=True)
  Path(__file__).with_name('results.json').write_text(json.dumps({'params':p,'times':t.tolist(),'vbm_module':module.__file__,'rows':rows},indent=2))
