"""Retained-row diagnostics for absolute-error tails; no estimator tuning."""
import os,json
from pathlib import Path
import numpy as np
from .probe_build import activate

def groups(es):
 p=list(range(len(es)));by={}
 def root(i):
  while p[i]!=i:p[i]=p[p[i]];i=p[i]
  return i
 for i,e in enumerate(es):by.setdefault(e['iy'],[]).append(i)
 for y,ii in by.items():
  for i in ii:
   for j in by.get(y+1,[]):
    if es[i]['lo']<=es[j]['hi']+1 and es[j]['lo']<=es[i]['hi']+1:p[root(i)]=root(j)
 out={}
 for i,e in enumerate(es):out.setdefault(root(i),[]).append(e)
 return list(out.values())

def cap(v):
 scale=max(v);v=(np.array(v)/scale)**2;b=(v[2]-2*v[1]+v[0])/2;a=v[1]-v[0]-b
 roots=np.roots([b,a,v[0]]) if abs(b)>1e-14 else [-v[0]/a]
 roots=[float(x.real) for x in roots if abs(complex(x).imag)<1e-10 and -1.5<x.real<0]
 if not roots:return dict(resolved=False,values=list(v),roots=[str(x) for x in np.roots([b,a,v[0]])])
 eta=min(-x for x in roots);linear=a-2*eta*b
 return dict(eta=eta,expansion=abs(b)*(eta+3)/linear if linear>0 else None)

def main():
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');out=b/'outer-fallback-cause-v3';out.mkdir(exist_ok=False);saved=json.loads((b/'shared-endpoint-final-v1/summary.json').read_text())['rows'];rr=[]
 for s in [1.3,.6098031856071731,1.3132706268694496,1.1072850494967577,1.2370961483485625]:
  old=next(r for r in saved if r['input']['s']==s and r['c']==0 and r['nbin']==16);i=old['input'];t=n.binary_cartesian_trace(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],source_bins=16,limb_darkening_c=0);es=t['boundary_diagnostics'];record=dict(input=i,trace=t,components=[])
  if not all(e['fill_level']==0 for e in es) or t['magnification']!=old['magnification']:
   record['status']='trace has refined trials or differs from scalar; excluded from row interpretation';rr.append(record);print(s,record['status'],flush=True);continue
  for g in groups(es):
   rows={}
   for e in g:rows.setdefault(e['iy'],0);rows[e['iy']]+=e['midpoint_area']/e['cell_spacing']**2
   yy=sorted(rows);values=[rows[y] for y in yy];component=dict(ys=yy,values=values,first=cap(values[:4]) if len(yy)>=4 else None,last=cap(values[-4:][::-1]) if len(yy)>=4 else None);record['components'].append(component)
  rr.append(record);print(s,[(len(c['ys']),c['first'],c['last']) for c in record['components']],flush=True)
 (out/'summary.json').write_text(json.dumps(dict(rows=rr,scope='Diagnostic components reconstructed from retained 8-neighbour runs; no coverage guarantee'),indent=2)+'\n')
if __name__=='__main__':main()
