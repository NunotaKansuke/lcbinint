"""Interval critical-root tubes; independent high precision spot audit."""
import argparse,hashlib,json,os,time
from pathlib import Path
os.environ['LCBININT_PROBE_STATS']='1'
from .probe_build import activate
import numpy as np
import mpmath as mp


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
 args.output.mkdir(parents=True,exist_ok=False);lc=activate();native=lc._lcbinint
 mp.mp.dps=70;rows=[];checks=0;failures=[]
 for s,q in [(1.3,1e-4),(1.1,1e-5),(.6,.3),(1.,1.),(2.,.1),(.7071067811865476,1.),(2.,1.)]:
  bins=1400;os.environ['LCBININT_CRITICAL_CONTINUATION']='1';native.reset_probe_counters()
  branches=native._binary_critical_curve_diagnostic(s,q,bins);points=np.concatenate([np.array(b) for b in branches]);z=points[:,0]+1j*points[:,1]
  qq=min(q,1/q);a=-abs(s) if q<1 else abs(s);m1=1/(1+qq);m2=qq*m1;k=m1/(z-a)**2+m2/z**2
  indices=np.rint((np.angle(k)%(2*np.pi))*bins/(2*np.pi)).astype(int)%bins
  groups=[points[indices==i] for i in range(bins)]
  if any(len(g)!=4 for g in groups):raise RuntimeError('phase grouping failed')
  start=time.perf_counter();proofs=[native._binary_critical_phase_enclosure(s,q,i,bins,[tuple(p) for p in groups[i]]) for i in range(bins)];proof_seconds=time.perf_counter()-start
  unresolved=[i for i,p in enumerate(proofs) if not p['resolved']]
  accepted=[i for i,p in enumerate(proofs) if p['resolved']]
  for i in accepted[::max(1,len(accepted)//20)]:
   qm=mp.mpf(q);qm=qm if qm<1 else 1/qm;am=mp.mpf(a);mm1=1/(1+qm);mm2=qm*mm1
   def kap(zz):return mm1/(zz-am)**2+mm2/zz**2
   for fraction in (mp.mpf('.125'),mp.mpf('.5'),mp.mpf('.875'),mp.mpf('1')):
    target=mp.exp(2j*mp.pi*(i+fraction)/bins)
    for j,p in enumerate(groups[i]):
     centre=mp.mpc(float(p[0]),float(p[1]));r=mp.mpf(proofs[i]['radii'][j])
     root=mp.findroot(lambda zz:kap(zz)-target,centre,solver='newton',tol=mp.mpf('1e-60'))
     checks+=1
     if abs(root-centre)>=r:failures.append(dict(s=s,q=q,index=i,j=j,fraction=str(fraction)))
  rows.append(dict(s=s,q=q,bins=bins,resolved=len(accepted),unresolved=unresolved,proof_seconds=proof_seconds,counters=native.probe_counters()))
  print(s,q,'resolved',len(accepted),'unresolved',len(unresolved),'proof seconds',proof_seconds,flush=True)
 extension=Path(native.__file__)
 data=dict(rows=rows,point_checks=checks,failures=failures,decimal_precision=mp.mp.dps,extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),scope='Root tubes only; source-disk classification and grid reachability are not accepted.')
 (args.output/'audit.json').write_text(json.dumps(data,indent=2))
 for name in ('src/lcbinint/magnification/critical_phase_enclosure.hpp','tests/diagnostics/recal2026/critical_phase_enclosure_audit.py'):
  source=Path(name);target=args.output/'source-snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
 if failures:raise RuntimeError('root outside certified tube')

if __name__=='__main__':main()
