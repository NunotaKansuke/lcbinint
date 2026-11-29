from pathlib import Path
import os,sys,json,hashlib,importlib.util
os.environ['PYTHONDONTWRITEBYTECODE']='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['XDG_CACHE_HOME']=str(HERE/'cache');os.environ['MPLCONFIGDIR']=str(HERE/'mpl')
spec=importlib.util.spec_from_file_location('bench',ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
np=b.np
sys.path.insert(0,'/rogue1_8/nunota/moasarc-ecosystem/integration/moasarc/python')
tool=Path('/rogue1_8/nunota/event/OB171630_KB230598/overleaf/KB230598_OB171630/tool');sys.path.insert(0,str(tool))
from event_data import load_event
import h5py
loaded=load_event('kb230598',data_mode='raw');meta=[];arrays={}
for data,record in zip(loaded.event,loaded.datasets):
 t=np.asarray(data.time,dtype=float);arrays[record.spec.name]=t;meta.append({'name':record.spec.name,'band':record.spec.band,'n':len(t),'time_min':float(t.min()),'time_max':float(t.max()),'path':str(record.path),'sha256':b.digest(record.path)})
path=Path('/rogue1_8/nunota/event/MB23162/mcmc_result/chain/full_kep_02.h5');best=(-np.inf,None,None)
with h5py.File(path) as f:
 lp=f['mcmc/log_prob'];chain=f['mcmc/chain']
 for start in range(0,lp.shape[0],8192):
  val=np.asarray(lp[start:start+8192]);t0s=np.asarray(chain[start:start+8192,:,0]);valid=np.isfinite(val)&np.isfinite(t0s)&(t0s>1000);i=int(np.argmax(np.where(valid,val,-np.inf)));ix=np.unravel_index(i,val.shape)
  if not valid[ix]:continue
  if val[ix]>best[0]:best=(float(val[ix]),start+int(ix[0]),int(ix[1]))
 row=np.asarray(chain[best[1],best[2]],dtype=float)
order=['t0','tE','u0','rho','q','s','alpha','piEN','piEE','g1','g2','g3','r_s','a_s'];p=dict(zip(order,row.tolist()));assert p['a_s']>.5
vector=[np.log(p['s']),np.log(p['q']),p['u0'],p['alpha'],np.log(p['rho']),np.log(p['tE']),p['t0'],p['piEN'],p['piEE'],p['g1'],p['g2'],p['g3'],p['r_s'],p['a_s']]
np.savez_compressed(HERE/'epochs.npz',**arrays)
result={'event':'KB230598','data_mode':'raw','datasets':meta,'total_epochs':sum(x['n'] for x in meta),'params':p,'vbm_vector':vector,'reference':'legacy sampled t0; no rebase or parameterization change','chain':{'path':str(path),'step':best[1],'walker':best[2],'log_prob':best[0]},'sky':{'ra_deg':269.4084583333333,'dec_deg':-28.64125833333333,'coordinates':'17:57:38.03 -28:38:28.53'},'native_lc_sha256':b.digest(b.lcbinint_native.__file__)}
(HERE/'inputs.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
