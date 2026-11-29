"""Reuse accepted phase tubes; solve only new midpoints of unresolved intervals."""
import argparse,hashlib,json,os,time
from pathlib import Path
from fractions import Fraction
import numpy as np
import mpmath as mp
from .probe_build import activate


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--depth',type=int,default=8);args=parser.parse_args()
 args.output.mkdir(parents=True,exist_ok=False);lc=activate();native=lc._lcbinint;mp.mp.dps=70
 rows=[];checks=0;failures=[]
 for s,q in [(1.3,1e-4),(1.1,1e-5),(.6,.3),(1.,1.),(2.,.1),(.7071067811865476,1.),(2.,1.)]:
  start=time.perf_counter();cache={};accepted=[];unresolved=[];attempts=0;initial_bins=64
  def proposals(index,bins):
   key=Fraction(index,bins)
   if key not in cache:cache[key]=native._binary_critical_phase_proposals(s,q,float(key)*2*np.pi)
   return cache[key]
  def visit(index,bins,depth):
   nonlocal attempts
   roots=proposals(index,bins);attempts+=1
   proof=native._binary_critical_phase_enclosure(s,q,index,bins,roots)
   if proof['resolved']:
    accepted.append(dict(index=index,bins=bins,roots=roots,proof=proof));return
   if depth>=args.depth:
    unresolved.append(dict(index=index,bins=bins));return
   # Left child's anchor is already cached. Only the right midpoint is new.
   visit(2*index,2*bins,depth+1);visit(2*index+1,2*bins,depth+1)
  for index in range(initial_bins):visit(index,initial_bins,0)
  elapsed=time.perf_counter()-start
  measure=sum((Fraction(1,a['bins']) for a in accepted),Fraction(0))+sum((Fraction(1,a['bins']) for a in unresolved),Fraction(0))
  if measure!=1:raise RuntimeError('phase partition incomplete')
  qm=mp.mpf(q);qm=qm if qm<1 else 1/qm;am=mp.mpf(-abs(s) if q<1 else abs(s));m1=1/(1+qm);m2=qm*m1
  def kappa(z):return m1/(z-am)**2+m2/z**2
  for arc in accepted[::max(1,len(accepted)//20)]:
   for f in (mp.mpf('.125'),mp.mpf('.5'),mp.mpf('.875'),mp.mpf('1')):
    target=mp.exp(2j*mp.pi*(arc['index']+f)/arc['bins'])
    for j,p in enumerate(arc['roots']):
     centre=mp.mpc(p[0],p[1]);root=mp.findroot(lambda z:kappa(z)-target,centre,solver='newton',tol=mp.mpf('1e-60'),maxsteps=100)
     mapped=root-m1/(mp.conj(root)-am)-m2/mp.conj(root)-am*m1
     proof=arc['proof'];lo=proof['source_lower'][j];hi=proof['source_upper'][j];checks+=1
     if abs(root-centre)>=mp.mpf(proof['radii'][j]) or not (lo[0]<=mapped.real<=hi[0] and lo[1]<=mapped.imag<=hi[1]):
      failures.append(dict(s=s,q=q,index=arc['index'],bins=arc['bins'],j=j,fraction=str(f)))
  row=dict(s=s,q=q,initial_bins=initial_bins,quartic_phase_requests=len(cache),additional_phase_requests=len(cache)-initial_bins,proof_attempts=attempts,accepted_intervals=len(accepted),unresolved=unresolved,seconds=elapsed,accepted=accepted)
  rows.append(row);print(s,q,'phase requests',len(cache),'accepted',len(accepted),'unresolved',len(unresolved),'seconds',elapsed,flush=True)
 extension=Path(native.__file__)
 (args.output/'audit.json').write_text(json.dumps(dict(rows=rows,point_checks=checks,failures=failures,decimal_precision=mp.mp.dps,extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),status='DIAGNOSTIC_ONLY: no runtime support acceptance'),indent=2))
 for name in ('src/lcbinint/magnification/critical_phase_enclosure.hpp','tests/diagnostics/recal2026/critical_adaptive_enclosure_audit.py'):
  source=Path(name);target=args.output/'source-snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
 if failures:raise RuntimeError('enclosure mismatch')

if __name__=='__main__':main()
