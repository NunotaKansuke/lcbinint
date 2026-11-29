from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,json,hashlib
R=Path.cwd();E=R/'evidence/epoch_reuse_20261020';P=R/'evidence/local_root_reuse_20261020/candidate-phase2-values.npz';data=np.load(P);times=np.load(R/'evidence/kb230598_api_comparison_20261018/epochs.npz');info=json.loads((R/'evidence/kb230598_api_comparison_20261018/inputs.json').read_text());coeff={'I':.5281,'V':.70025,'MOA-Red':.614175,'MOA-V':.70025};rows=[]
for profile in ['uniform','paper_ld']:
 groups={}
 for ds in info['datasets']:groups.setdefault(0. if profile=='uniform' else coeff[ds['band']],[]).append(times[ds['name']])
 for gi,ld in enumerate(sorted(groups)):
  t=np.concatenate(groups[ld]);key=f'kepler__{profile}__{gi}';v=data[key+'__mu'];j=data[key+'__jacobian'];t,indices=np.unique(t,return_index=True);values=np.column_stack((v[indices],j[indices]));selected=set();leaves=0;maxerr=np.zeros(2);pending=[(0,len(t))]
  while pending:
   lo,hi=pending.pop();count=hi-lo
   if count<=9:selected.update(range(lo,hi));leaves+=1;continue
   a,b=t[lo],t[hi-1];targets=(a+b)/2+(b-a)/2*np.cos(np.linspace(np.pi,0,9));nodes=np.unique(np.clip(np.searchsorted(t,targets),lo,hi-1));xn=2*(t[nodes]-a)/(b-a)-1;x=2*(t[lo:hi]-a)/(b-a)-1
   if len(nodes)<4:pending.extend([(lo,(lo+hi)//2),((lo+hi)//2,hi)]);continue
   difference=xn[:,None]-xn[None,:];np.fill_diagonal(difference,1);weights=1/np.prod(difference,axis=1);delta=x[:,None]-xn;hit=delta==0;den=np.where(hit,1,delta);basis=weights/den;normal=basis.sum(axis=1);basis/=normal[:,None];where=np.flatnonzero(hit.any(axis=1));basis[where]=hit[where];estimate=basis@values[nodes];err=np.abs(estimate-values[lo:hi])/np.maximum(np.abs(values[lo:hi]),1);ev=float(np.max(err[:,0]));eg=float(np.max(err[:,1:]));
   if np.isfinite(estimate).all() and ev<=1e-5 and eg<=1e-3:selected.update(nodes.tolist());leaves+=1;maxerr=np.maximum(maxerr,[ev,eg])
   else:mid=(lo+hi)//2;pending.extend([(lo,mid),(mid,hi)])
  rows.append({'profile':profile,'limb':ld,'unique_epochs':len(t),'selected_epochs':len(selected),'compression_ratio':len(t)/len(selected),'accepted_leaf_blocks':leaves,'value_scaled_error':float(maxerr[0]),'jacobian_scaled_error':float(maxerr[1])});print(rows[-1],flush=True)
(E/'compression-probe.json').write_text(json.dumps({'scope':'offline oracle compression using all reference values and physical Jacobians at one fixed parameter vector; no speed claim or production adoption','source':str(P),'sha256':hashlib.sha256(P.read_bytes()).hexdigest(),'rows':rows},indent=2)+'\n')
